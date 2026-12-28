"""Russian speech in the voices of the film: OmniVoice from WanGP, several lines per pass.

A voice cloned straight from an English or German recording brings its accent along, up to words nobody can recognise. So every voice first
says a few long Russian phrases; the clearest of them that sounds most like the person becomes the sample for all of its lines.
Speech recognition then listens to every line, and a line it cannot understand is recorded again."""
import contextlib
import json
import math
import os
import re
import sys
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    os.chdir(Path(__file__).resolve().parents[3])
from plugins.scene_studio.studio import ffmpeg_tools as ff
from plugins.scene_studio.studio.worker_runner import log

WEIGHTS = ('omnivoice_bf16.safetensors', 'omnivoice/config.json', 'omnivoice/tokenizer.json', 'omnivoice/tokenizer_config.json', 'omnivoice/chat_template.jinja',
           'omnivoice/audio_tokenizer/config.json', 'omnivoice/audio_tokenizer/preprocessor_config.json', 'omnivoice/audio_tokenizer/audio_tokenizer_bf16.safetensors')
PHRASES = ('Здравствуйте, меня хорошо слышно? Сегодня я расскажу вам одну историю, которая случилась прошлым летом.',
           'Мы долго шли по дороге, потом увидели большой старый дом, и сразу стало понятно, что нам нужно туда.',
           'Знаешь, что самое интересное? Всё это время ключи лежали на столе, прямо у нас перед глазами.',
           'Давайте попробуем ещё раз, только теперь немного медленнее, чтобы ничего важного не пропустить.')
STEPS, BATCH = 24, 12
UNCLEAR = .35  # share of wrong letters: the recogniser didn't get the line


def plain(text):
    return re.sub(r'[^а-яa-z0-9]+', ' ', text.lower().replace('ё', 'е')).strip()


def mistakes(expected, heard):
    """Share of letters that differ, 0 for the same words."""
    a, b = plain(expected), plain(heard)
    row = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        corner, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            corner, row[j] = row[j], min(row[j]+1, row[j-1]+1, corner+(x != y))
    return row[-1]/max(1, len(a))


def whole_phrases(audio, rate, intervals, longest=10):
    """The start of a voice sample without a phrase cut in the middle: a cut word would leak into every line."""
    import numpy as np
    pieces, position, total = [], 0., 0.
    for start, end in intervals or [(0, len(audio)/rate)]:
        length = end-start
        if pieces and total+length > longest:
            break
        pieces.append(audio[int(position*rate):int((position+length)*rate)])
        position += length
        total += length
    sound = np.concatenate(pieces)
    if len(sound) > (longest+1)*rate:  # one long recording: end it in the quietest place
        step = int(rate*.05)
        first = int(longest*.6*rate)
        power = [float((sound[i:i+step]**2).mean()) for i in range(first, int(longest*rate)-step, step)]
        pieces = [sound[:first+int(np.argmin(power))*step]]
    silence = np.zeros(int(rate*.15), 'float32')
    return np.concatenate([part for piece in pieces for part in (piece, silence)])


def ensure_weights():
    from plugins.scene_studio.studio.acceleration import CKPTS, snapshot
    if not all((CKPTS/name).is_file() for name in WEIGHTS):
        log('Скачиваю синтезатор речи OmniVoice (1,6 ГБ) — один раз…')
        snapshot('DeepBeepMeep/TTS', CKPTS, list(WEIGHTS), log)
    return CKPTS


class Speaker:
    """OmniVoice outside the WanGP queue: only so can lines be spoken together and to a given length."""
    def __enter__(self):
        import torch
        from shared.attention import attention_shared_state
        from models.TTS.omnivoice.pipeline import OmniVoicePipeline
        root = ensure_weights()
        log('Загружаю синтезатор русской речи…')
        self.pipeline = OmniVoicePipeline(str(root/'omnivoice_bf16.safetensors'), ckpt_root=root, device=torch.device('cuda'))
        self.model = self.pipeline.model.to('cuda')
        self.pipeline.audio_tokenizer.to('cuda')
        self.rate = self.pipeline.sample_rate
        self.scope = contextlib.ExitStack()
        self.scope.enter_context(torch.inference_mode())
        self.scope.enter_context(attention_shared_state())
        return self

    def __exit__(self, *_):
        self.scope.close()

    def voice(self, path, text):
        return self.model.create_voice_clone_prompt(str(path), text)

    def say(self, texts, voices, seconds, seed):
        """One recording per text. seconds: length of each, None for a natural one.

        The decoding is OmniVoice's own; here all lines go through the network together, which is many times faster."""
        import torch
        from models.TTS.omnivoice.modeling_omnivoice import OmniVoiceGenerationConfig, _get_time_steps, _gumbel_sample
        torch.manual_seed(seed)
        config = OmniVoiceGenerationConfig(num_step=STEPS, guidance_scale=2., class_temperature=0.)
        model, count, cuda = self.model, len(texts), torch.device('cuda')
        task = model._preprocess_all(text=list(texts), language=['russian']*count, ref_text=None, ref_audio=None, voice_clone_prompt=list(voices),
                                     instruct=None, preprocess_prompt=True, speed=None, duration=list(seconds))
        blank, books, lengths = model.config.audio_mask_id, model.config.num_audio_codebook, task.target_lens
        full = [model._prepare_inference_inputs(task.texts[i], lengths[i], task.ref_texts[i], task.ref_audio_tokens[i], task.langs[i], task.instructs[i],
                                                config.denoise) for i in range(count)]
        guided = [(x['input_ids'][0], x['audio_mask'][0]) for x in full]
        free = [(ids[:, -length:], mask[-length:]) for (ids, mask), length in zip(guided, lengths)]

        def pack(rows):
            width = max(ids.shape[1] for ids, _ in rows)
            tokens = torch.zeros(len(rows), books, width, dtype=torch.long, device=cuda)
            audio = torch.zeros(len(rows), width, dtype=torch.bool, device=cuda)
            real = torch.zeros(len(rows), 1, 1, width, dtype=torch.bool, device=cuda)
            for i, (ids, mask) in enumerate(rows):
                size = ids.shape[1]
                tokens[i, :, :size], audio[i, :size], real[i, ..., :size] = ids, mask, True
            return tokens, audio, real
        ends = [ids.shape[1] for ids, _ in guided]
        guided, free = pack(guided), pack(free)
        done = [torch.full((books, length), blank, dtype=torch.long, device=cuda) for length in lengths]
        times = _get_time_steps(t_start=0., t_end=1., num_step=STEPS, t_shift=config.t_shift, device=cuda).tolist()
        penalty = torch.arange(books, device=cuda).view(1, -1, 1)*config.layer_penalty_factor
        left = [length*books for length in lengths]
        for step in range(STEPS):
            told, untold = (model(input_ids=tokens, audio_mask=audio, attention_mask=real).logits for tokens, audio, real in (guided, free))
            for i, length in enumerate(lengths):
                share = left[i] if step == STEPS-1 else min(left[i], math.ceil(length*books*(times[step+1]-times[step])))
                left[i] -= share
                if share <= 0:
                    continue
                guess, score = model._predict_tokens_with_scoring(told[i:i+1, :, ends[i]-length:ends[i]], untold[i:i+1, :, :length], config)
                score = score-penalty
                if config.position_temperature > 0:
                    score = _gumbel_sample(score, config.position_temperature)
                score = score.masked_fill(done[i][None] != blank, -float('inf'))
                best = torch.topk(score.flatten(), share).indices
                flat = done[i].flatten()
                flat[best] = guess.flatten()[best]
                done[i] = flat.view(books, length)
                guided[0][i, :, ends[i]-length:ends[i]] = done[i]
                free[0][i, :, :length] = done[i]
        return [model._decode_and_post_process(done[i].cpu(), task.ref_rms[i], config) for i in range(count)]


class Listener:
    """The recogniser of step 1 checks what the synthesizer has really said."""
    def __init__(self):
        from plugins.scene_studio.studio.acceleration import FasterTranscriber
        self.model = FasterTranscriber('medium', lambda _: None).model

    def hear(self, audio, rate, language=None):
        import numpy as np
        from scipy.signal import resample_poly
        common = math.gcd(rate, 16000)
        sound = resample_poly(np.asarray(audio, 'float32'), 16000//common, rate//common).astype('float32')
        parts, info = self.model.transcribe(np.pad(sound, (1600, 8000)), beam_size=4, language=language, condition_on_previous_text=False)
        return ' '.join(part.text.strip() for part in parts), info.language


def likeness(first, rate, others, others_rate):
    """How much each recording sounds like the first one, by WanGP's voice prints."""
    import numpy as np
    from scipy.signal import resample_poly
    from plugins.scene_studio.studio import speakers

    def slow(sound, r):
        common = math.gcd(r, 16000)
        return resample_poly(sound, 16000//common, r//common).astype('float32')
    sounds = [slow(first, rate)]+[slow(sound, others_rate) for sound in others]
    at = np.cumsum([0]+[len(sound) for sound in sounds])/16000
    with speakers.VoicePrints(np.concatenate(sounds)) as model:
        prints, known = model.prints([(at[i], at[i+1]) for i in range(len(sounds))])
    prints = {int(i): p/np.linalg.norm(p) for i, p in zip(known, prints)}
    return [float(prints[0]@prints[i+1]) if 0 in prints and i+1 in prints else 0. for i in range(len(others))]


def russian_sample(voice, folder, speaker, listener):
    """(recording, its text) in Russian for one voice of the film. Made once per voice sample."""
    import soundfile as sf
    target = Path(folder)/f"ru_{voice['digest'][:16]}.wav"
    note = target.with_suffix('.json')
    if target.is_file() and note.is_file():
        return target, json.loads(note.read_text(encoding='utf-8'))['text']
    target.parent.mkdir(parents=True, exist_ok=True)
    audio, rate = sf.read(voice['sample'], dtype='float32')
    audio = whole_phrases(audio.mean(axis=1) if audio.ndim > 1 else audio, rate, voice.get('intervals'))
    text, language = listener.hear(audio, rate)
    clean = target.with_name(target.stem+'_source.wav')
    sf.write(clean, audio, rate)
    if language == 'ru' and text:
        clean.replace(target)
    else:
        log(f"{voice['name']}: готовлю русский образец голоса, чтобы не было акцента…")
        source = speaker.voice(clean, text or '...')
        takes = speaker.say(PHRASES*2, [source]*(2*len(PHRASES)), [None]*(2*len(PHRASES)), 1)
        near = likeness(audio, rate, takes, speaker.rate)
        marks = []
        for i, take in enumerate(takes):
            heard, spoken = listener.hear(take, speaker.rate)
            marks.append((mistakes(PHRASES[i % len(PHRASES)], heard)+(spoken != 'ru')-near[i]/2, i))
        best = min(marks)[1]
        text = PHRASES[best % len(PHRASES)]
        sf.write(target, takes[best], speaker.rate)
        clean.unlink(missing_ok=True)
    note.write_text(json.dumps({'text': text}, ensure_ascii=False), encoding='utf-8')
    return target, text


def record(jobs, voices, speaker, listener, tempo):
    """Speak every job into its file. A line that is too long for its place is also recorded shorter, an unclear one again."""
    import soundfile as sf

    def take(batch, seconds, seed):
        return speaker.say([job['text'] for job in batch], [voices[job['voice']] for job in batch], seconds, seed)

    def errors(job, sound):
        if len(re.findall('[a-z]', job['text'], re.I)) > len(re.findall('[а-яё]', job['text'], re.I)):
            return 0.  # a foreign name alone: it is heard in Russian letters
        return mistakes(job['text'], listener.hear(sound, speaker.rate, 'ru')[0])
    jobs = sorted(jobs, key=lambda job: len(job['text']))
    fresh = [job for job in jobs if not Path(job['raw']).is_file()]
    total, count = len(fresh), 0
    for start in range(0, total, BATCH):
        batch = fresh[start:start+BATCH]
        best = [(errors(job, sound), sound) for job, sound in zip(batch, take(batch, [None]*len(batch), 7))]
        for seed in (8, 9):
            again = [i for i, (wrong, _) in enumerate(best) if wrong > UNCLEAR]
            if not again:
                break
            for i, sound in zip(again, take([batch[i] for i in again], [None]*len(again), seed)):
                best[i] = min(best[i], (errors(batch[i], sound), sound), key=lambda x: x[0])
        for job, (_, sound) in zip(batch, best):
            part = Path(job['raw']+'.part.wav')
            sf.write(part, sound, speaker.rate)
            part.replace(job['raw'])
        count += len(batch)
        log(f'Озвучка: готово {count}/{total} новых реплик')
    long = []
    for job in jobs:
        length = ff.speech_length(job['raw'])
        if length > tempo*job['target'] and not Path(job['short']).is_file():
            long.append((job, max(job['target'], length/1.6)))
    if long:
        log(f'Озвучка: {len(long)} реплик не помещаются по времени, записываю их быстрее…')
    for start in range(0, len(long), BATCH):
        batch = long[start:start+BATCH]
        for (job, _), sound in zip(batch, take([job for job, _ in batch], [seconds for _, seconds in batch], 7)):
            natural, rate = sf.read(job['raw'], dtype='float32')
            if errors(job, sound) <= max(.15, mistakes(job['text'], listener.hear(natural, rate, 'ru')[0])+.1):  # hurried, but still clear
                part = Path(job['short']+'.part.wav')
                sf.write(part, sound, speaker.rate)
                part.replace(job['short'])


def main(folder):
    plan = json.loads((Path(folder)/'dub'/'jobs.json').read_text(encoding='utf-8'))
    with Speaker() as speaker:
        listener = Listener()
        voices = {name: speaker.voice(*russian_sample(voice, Path(folder)/'voices', speaker, listener)) for name, voice in plan['voices'].items()}
        record(plan['jobs'], voices, speaker, listener, plan['tempo'])


if __name__ == '__main__':
    main(sys.argv[1])
