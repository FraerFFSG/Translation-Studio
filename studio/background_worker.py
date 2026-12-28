"""Split the sound of a film into voices and everything else with WanGP's BS-RoFormer.

Two files in <project>/background: mix.flac is the original sound, vocals.flac the voices; their difference is the music, noises and
effects. Both are kept at half level: a loud film must not clip."""
import re
import sys
from pathlib import Path

RATE = 44100
LEVEL = .5


def weights(path):
    """audio-separator's checkpoint under the names of WanGP's own model."""
    import torch
    old = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    old = old.get('state_dict', old)
    new = {}
    for name, value in old.items():
        value = value.to(torch.bfloat16)
        if name.endswith('rotary_embed.freqs'):
            continue
        if m := re.match(r'layers\.(\d+)\.([01])\.layers\.0\.([01])\.(.+)', name):
            base = f'layers.{m[1]}.{("time", "freq")[int(m[2])]}.{("attn", "ff")[int(m[3])]}.'
            if m[4] == 'to_qkv.weight':
                for part, tensor in zip('qkv', value.chunk(3)):
                    new[f'{base}{part}.weight'] = tensor.clone()
                continue
            rest = {'norm.gamma': 'norm.weight', 'to_gates.weight': 'gates.weight', 'to_gates.bias': 'gates.bias', 'to_out.0.weight': 'out.weight',
                    'net.0.gamma': 'norm.weight', 'net.1.weight': 'fc1.weight', 'net.1.bias': 'fc1.bias', 'net.4.weight': 'fc2.weight', 'net.4.bias': 'fc2.bias'}
            new[base + rest[m[4]]] = value
        elif m := re.match(r'band_split\.to_features\.(\d+)\.([01])\.(gamma|weight|bias)', name):
            new[f'band_split.{m[1]}.' + ('norm.weight' if m[2] == '0' else f'proj.{m[3]}')] = value
        elif m := re.match(r'mask_estimators\.0\.to_freqs\.(\d+)\.0\.([02])\.(weight|bias)', name):
            new[f'mask.{m[1]}.fc{1 if m[2] == "0" else 2}.{m[3]}'] = value
        elif name == 'final_norm.gamma':
            new['final_norm.weight'] = value
        else:
            raise RuntimeError(f'Неизвестная часть модели разделения звука: {name}')
    return new


def load(log):
    import torch
    from preprocessing.roformer import model as roformer
    from preprocessing.roformer.assets import FILENAME, query_download_def
    from shared.utils import files_locator as fl
    ready = fl.locate_file(f'roformer/{FILENAME}', error_if_none=False)
    older = fl.locate_file('roformer/model_bs_roformer_ep_317_sdr_12.9755.ckpt', error_if_none=False)
    if not ready and not older:
        log('Загрузка модели разделения звука…')
        from shared.utils.download import process_files_def_if_needed
        process_files_def_if_needed(query_download_def())
        ready = fl.locate_file(f'roformer/{FILENAME}')
    if ready:
        from safetensors.torch import load_file
        state = load_file(ready)
    else:
        state = weights(older)
    with torch.device('meta'):
        model = roformer.BSRoformer()
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(torch.bfloat16).eval().requires_grad_(False).to('cuda'), roformer.CHUNK


def missing(done, duration, longest=300.):
    """Stretches of the film whose voices are not separated yet, in pieces that fit into memory."""
    result, cursor = [], 0.
    for start, end in [*sorted(done), (duration, duration)]:
        while start-cursor > .05:
            result.append([cursor, min(start, cursor+longest)])
            cursor = result[-1][1]
        cursor = max(cursor, end)
    return result


def speech(path, log):
    """Where the separated voices say words, not laugh or shout: spans of Silero VAD."""
    import numpy as np
    import soundfile as sf
    from faster_whisper.vad import get_vad_model
    from scipy.signal import resample_poly
    log('Отличаю слова от смеха и криков…')
    listen, spans, size, at = get_vad_model(), [], 512*441*20, 0  # whole windows of 512 samples at 16 kHz
    with sf.SoundFile(path) as file:
        while at < file.frames:
            sound = resample_poly(file.read(size, dtype='float32', always_2d=True).mean(axis=1)/LEVEL, 160, 441).astype('float32')
            sound = np.pad(sound, (0, -len(sound) % 512))
            likely = np.asarray(listen(sound)).reshape(-1)
            for a, b in runs(likely > .15):
                if likely[a:b].max() > .3:
                    spans.append([round(at/RATE+a*.032, 3), round(at/RATE+b*.032, 3)])
            at += size
    return spans


def runs(flags):
    """[(first, end)] of every unbroken stretch of True."""
    import numpy as np
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(flags, dtype='int8'), [0]])))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def separate(source, folder, duration, done, log):
    """done: stretches that vocals.flac already holds, from an earlier version of the plugin."""
    import numpy as np
    import soundfile as sf
    import torch
    from plugins.scene_studio.studio import ffmpeg_tools as ff
    from shared.attention import attention_shared_state
    mix_path, vocal_path = folder/'mix.flac', folder/'vocals.flac'
    done = done if mix_path.is_file() and vocal_path.is_file() else []
    if not done:
        ff.original_sound(source, mix_path, duration, RATE, LEVEL)
    todo = missing(done, duration)
    amount, finished = sum(b-a for a, b in todo), 0.
    if not todo:
        return
    model, size = load(log)
    known = sf.SoundFile(vocal_path) if done else None
    hop, partial = size*3//4, folder/'.vocals.flac'
    ramp = torch.linspace(0, 1, size-hop+2, device='cuda')[1:-1]
    fade = torch.cat([ramp, torch.ones(2*hop-size, device='cuda'), ramp.flip(0)])
    with sf.SoundFile(mix_path) as mix, sf.SoundFile(partial, 'w', samplerate=RATE, channels=2, format='FLAC', subtype='PCM_16') as out, torch.inference_mode(), attention_shared_state():
        total, position = mix.frames, 0

        def copy(until):
            nonlocal position
            while position < until:
                count = min(until-position, 10*RATE)
                block = np.zeros((count, 2), 'float32')
                if known and position < known.frames:
                    known.seek(position)
                    piece = known.read(count, dtype='float32', always_2d=True)
                    block[:len(piece)] = piece
                out.write(block)
                position += count
        for start, end in todo:
            first, last = round(start*RATE), min(total, round(end*RATE))
            if last <= first:
                continue
            begin = max(0, min(first-(size-hop), total-size))  # the ramp of the first window stays outside
            windows = list(range(begin, max(begin+1, last), hop))
            voices, weight = torch.zeros(2, windows[-1]-begin+size), torch.zeros(windows[-1]-begin+size)
            for at in windows:
                mix.seek(min(at, total))
                sound = mix.read(size, dtype='float32', always_2d=True)
                sound = np.pad(sound, ((0, size-len(sound)), (0, 0)))/LEVEL
                scale = max(1., float(np.abs(sound).max())/.9)
                part = torch.from_numpy(sound.T.copy()).to('cuda')/scale
                if part.abs().max() > 1e-5:
                    voices[:, at-begin:at-begin+size] += (model(part[None])[0]*scale*fade).cpu()
                weight[at-begin:at-begin+size] += fade.cpu()
                heard = min(last, at+hop)/RATE-start
                log(f'Фон: {min(amount, finished+max(0, heard)):.1f}/{amount:.1f} с')
            finished += end-start
            copy(first)
            piece = (voices/weight.clamp_min(1e-3))[:, position-begin:last-begin].T.numpy()
            out.write(np.clip(piece*LEVEL, -1, 1))
            position = last
        copy(total)
    if known:
        known.close()
    partial.replace(vocal_path)


def main(folder):
    from plugins.scene_studio.studio import pipeline as p, soundtrack
    from plugins.scene_studio.studio.worker_runner import log
    m = p.Manifest(folder)
    out = m.folder/'background'
    out.mkdir(exist_ok=True)
    log('Загружаю модель, которая отделяет голоса от музыки и шумов…')
    stamp, before, duration = soundtrack.source_stamp(m), m.data.get('background') or {}, m.data['probe']['duration']
    separate(m.data['source'], out, duration, before.get('regions', []) if before.get('source') == stamp else [], log)
    m.data['background'] = {'source': stamp, 'regions': [[0., duration]], 'speech': speech(out/'vocals.flac', log)}
    m.save()
    log('Голоса отделены от фона.')


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root))
    import os
    os.chdir(root)
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    main(Path(sys.argv[1]).resolve())
