"""The sound of the finished film: the original music and noises with Russian lines instead of the original words.

The original voice is taken out wherever it says something, also words that were not recognised; laughter and shouts between the lines may
stay. A Russian line begins when the original voice really does and is as loud as the voices of the film are."""
import math
from functools import lru_cache
from pathlib import Path

from .background_worker import LEVEL, RATE

VERSION = 2
FADE = .05
# What stays of the original voice.
KEEP = {'sounds': 'Убрать слова, оставить смех и крики', 'none': 'Убрать полностью', 'all': 'Оставить всё, кроме переведённых реплик'}


def source_stamp(manifest):
    info = Path(manifest.data['source']).stat()
    return [info.st_size, info.st_mtime_ns]


def background_ready(manifest):
    """The voices were separated in the whole of this very film."""
    done, folder = manifest.data.get('background') or {}, manifest.folder/'background'
    try:
        if done.get('source') != source_stamp(manifest):
            return False
    except (OSError, KeyError):
        return False
    from .background_worker import missing
    return ('speech' in done and not missing(done.get('regions', []), manifest.data['probe']['duration'])
            and all((folder/name).is_file() for name in ('mix.flac', 'vocals.flac')))


def clean_voice(manifest, rate, folder):
    """Speech without music and noise for voice samples; the original sound when it was not separated."""
    import soundfile as sf
    from . import ffmpeg_tools as ff
    ready = background_ready(manifest)
    source = manifest.folder/'background'/'vocals.flac' if ready else manifest.data['source']
    path = ff.cut_audio(source, 0, manifest.data['probe']['duration'], folder/'original_24k.wav', rate=rate)
    audio, rate = sf.read(path, dtype='float32')
    return (audio/LEVEL if ready else audio), rate


@lru_cache(maxsize=4)
def _weighting(rate):
    """ITU-R BS.1770 weighting: loudness as people hear it."""
    def shelf(gain, q, centre):
        k = math.tan(math.pi*centre/rate)
        high, band = 10**(gain/20), (10**(gain/20))**.4996667741545416
        norm = 1+k/q+k*k
        return [(high+band*k/q+k*k)/norm, 2*(k*k-high)/norm, (high-band*k/q+k*k)/norm], [1, 2*(k*k-1)/norm, (1-k/q+k*k)/norm]
    k, q = math.tan(math.pi*38.13547087602444/rate), .5003270373238773
    norm = 1+k/q+k*k
    return shelf(3.999843853973347, .7071752369554196, 1681.974450955533), ([1, -2, 1], [1, 2*(k*k-1)/norm, (1-k/q+k*k)/norm])


def loudness(audio, rate=RATE):
    """Loudness of the active part in LUFS-like dB; pauses don't count. None for silence."""
    import numpy as np
    from scipy.signal import lfilter
    audio = np.asarray(audio, dtype='float64')
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)
    if len(audio) < rate*.05:
        return None
    for b, a in _weighting(rate):
        audio = lfilter(b, a, audio, axis=0)
    block, step = min(len(audio), int(rate*.1)), int(rate*.05)
    power = np.concatenate([[0], np.cumsum(audio[:, 0]**2+audio[:, 1]**2)])
    starts = np.arange(0, len(audio)-block+1, step)
    levels = (power[starts+block]-power[starts])/block
    if levels.max() < 1e-7:
        return None
    active = levels[levels > levels.max()*10**-2]
    active = active[active > active.mean()*10**-1]
    return float(-.691+10*np.log10(active.mean()))


def limit(audio, ceiling=.9, rate=RATE):
    """Peaks are pressed smoothly, a few milliseconds ahead of time."""
    import numpy as np
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    peak = np.maximum(np.abs(audio[:, 0]), np.abs(audio[:, 1]))  # much faster than max(axis=1)
    if not len(peak) or peak.max() <= ceiling:
        return audio
    size = int(rate*.004) | 1
    gain = uniform_filter1d(minimum_filter1d(np.minimum(1, ceiling/np.maximum(peak, 1e-9)), 2*size+1), size)
    return audio*gain[:, None]


def even(audio, rate=RATE, most=6.):
    """Bring the words of one line closer together: a synthetic voice sometimes swallows or shouts one."""
    import numpy as np
    from scipy.ndimage import uniform_filter1d
    power = uniform_filter1d((audio**2).astype('float64'), int(rate*.25))
    active = power > power.max()*10**-2.5
    if power.max() < 1e-8:
        return audio
    middle = 10*np.log10(power[active].mean())
    change = np.clip((middle-10*np.log10(np.maximum(power, 1e-12)))*.4, -most, most)
    change[~active] = np.minimum(change[~active], 0)
    return audio*10**(uniform_filter1d(change, int(rate*.1))/20)


def middle_of(audio):
    """Stereo to mono."""
    return (audio[:, 0]+audio[:, 1])*.5


def powers(audio, step):
    """Mean power of every `step` samples, the last piece may be shorter."""
    import numpy as np
    if not len(audio):
        return np.zeros(0)
    starts = np.arange(0, len(audio), step)
    return np.add.reduceat(audio.astype('float64')**2, starts)/np.diff([*starts, len(audio)])


def promptly(audio, rate=RATE):
    """Without the breath before the first word: with it the line sounds late."""
    import numpy as np
    block = int(rate*.02)
    power = powers(audio, block)
    if not len(power) or power.max() < 1e-9:
        return audio
    first = int(np.argmax(power > power.max()*10**-2.4))*block
    return audio[first-int(rate*.06):] if first > rate*.12 else audio


def targets(levels, backgrounds):
    """Wanted loudness of every line: the usual level of the film's voices, a third of the original's own differences, never drowned."""
    known = sorted(x for x in levels if x is not None)
    middle = known[len(known)//2] if known else -20.
    result = []
    for level, behind in zip(levels, backgrounds):
        wanted = middle + (max(-3., min(3., (level-middle)*.35)) if level is not None else 0)
        if behind is not None:
            wanted = max(wanted, min(behind+4, middle+5))
        result.append(wanted)
    return result, middle


def spoken_bounds(voices, start, end, low, high):
    """Where the original voice really begins and ends, a little beyond the recognised words. voices starts at second `low`."""
    step = int(RATE*.02)
    power = powers(voices, step)
    if not len(power):
        return start, end
    index = lambda t: min(len(power)-1, max(0, int((t-low)*RATE/step)))
    a, b = index(start), index(end)
    level = max(float(power[a:b+1].max()), 1e-9)*10**-2.8
    first, last = index(high[0]), index(high[1])
    quiet = 0
    while a > first and quiet < 3:  # three quiet moments in a row end the word
        a -= 1
        quiet = quiet+1 if power[a] < level else 0
    quiet = 0
    while b < last and quiet < 3:
        b += 1
        quiet = quiet+1 if power[b] < level else 0
    return min(start, low+a*step/RATE), max(end, low+(b+1)*step/RATE)


def join(spans, gap=.6):
    """Overlapping and nearly touching spans become one."""
    result = []
    for start, end in sorted(spans):
        if result and start-result[-1][1] < gap:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([start, end])
    return result


def voice_start(voice, low, start, end, before, spans):
    """When the original voice begins a line: speech recognition often notices the first word up to a second too late.

    voice starts at second `low`; before: end of the previous line; spans: where the voice speaks."""
    import numpy as np
    step = int(RATE*.01)
    mono = middle_of(voice)
    power = powers(mono[:len(mono)//step*step], step)
    index = lambda t: min(len(power), max(0, round((t-low)*RATE/step)))
    if not len(power) or index(end) <= index(start):
        return start
    near = [a for a, b in spans if a < min(end, start+.4) and b > start-.15]
    if not near:
        return start
    first, floor = near[0], power[index(start):index(end)].max()*10**-2.5
    if first >= max(before-.05, start-.8):
        at = index(first)
        while at < index(first+.1) and power[at] <= floor:
            at += 1
        back = at
        while back > index(max(before, first-.35)) and at-back <= 8:  # the detector misses a soft first syllable
            back -= 1
            if power[back] > floor:
                at = back
        return min(start+.4, low+at*step/RATE)
    # The voice goes on from the line before: a new phrase begins after the nearest short dip.
    a, b = index(max(before-.1, start-.3)), index(start+.1)
    if b-a < 5:
        return start
    soft = np.convolve(power[a:b], np.ones(3)/3, 'same')
    dip = int(soft[1:-1].argmin())+1
    return low+(a+dip)*step/RATE if soft[dip] < np.median(soft)*.1 else start


def sounding(audio):
    """(first, last) second with speech in a Russian line: takes begin and end with silence."""
    import numpy as np
    step = int(RATE*.01)
    power = powers(audio, step)
    if not len(power) or power.max() <= 0:
        return 0., len(audio)/RATE
    heard = np.flatnonzero(power > power.max()*10**-2.4)
    return heard[0]*.01, min(len(audio)/RATE, (heard[-1]+1)*.01)


def film_lines(manifest):
    """Every spoken line of the film: (start, end, file of the Russian speech)."""
    result = []
    for scene in manifest.data['scenes']:
        if not scene.get('dub_audio'):
            continue
        for segment, text in zip(scene.get('segments', []), scene.get('ru') or []):
            entry = scene.get('speech_lines', {}).get(f'{segment["start"]:.3f}:{segment["end"]:.3f}', {})
            if str(text or '').strip() and Path(entry.get('fitted', 'missing')).is_file():
                result.append((segment['start'], segment['end'], entry['fitted']))
    return sorted(result)


def build(manifest, target, log, fixed=()):
    """Write the whole soundtrack as one continuous file. fixed: (start, end) of scenes whose lips already follow the Russian speech."""
    import numpy as np
    import soundfile as sf
    from . import ffmpeg_tools as ff
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock
    from scipy.signal import resample_poly
    folder, duration = manifest.folder/'background', manifest.data['probe']['duration']
    lines = film_lines(manifest)
    said = sorted((g['start'], g['end']) for s in manifest.data['scenes'] for g in s.get('segments', []))
    heard = manifest.data['probe'].get('has_audio', True)
    separated = heard and background_ready(manifest)
    mix_path = folder/'mix.flac'
    if heard and not separated:  # without the separation the original is only turned down under the lines
        folder.mkdir(exist_ok=True)
        mix_path = folder/'.plain.flac'
        ff.original_sound(manifest.data['source'], mix_path, duration, RATE, LEVEL)
    mix = sf.SoundFile(mix_path) if heard else None
    vocals = sf.SoundFile(folder/'vocals.flac') if separated else None
    keep = manifest.data.get('original_voice', 'sounds')
    talk = manifest.data['background']['speech'] if separated else []
    total = round(duration*RATE)
    one_reader = Lock()

    def read(file, start, count):
        if file is None or start >= file.frames:
            return np.zeros((count, 2), 'float32')
        with one_reader:
            file.seek(max(0, start))
            data = file.read(count, dtype='float32', always_2d=True)
        data /= LEVEL
        return np.pad(data, ((0, count-len(data)), (0, 0)))

    def original(i):
        """What the film has under a line: (loudness of the voice, of the rest, bounds and sound of the voice, where it begins)."""
        start, end, _ = lines[i]
        before = max((b for a, b in said if a < start), default=0.)  # an untranslated neighbour keeps its words
        after = min((a for a, b in said if a > start), default=duration)
        low, top = max(0., min(before, start), start-.9), min(duration, max(after, end), end+.9)
        voice = read(vocals or mix, round(low*RATE), max(1, round((top-low)*RATE)))
        inner = slice(round((start-low)*RATE), round((end-low)*RATE))
        rest = loudness((read(mix, round(low*RATE), len(voice))-voice)[inner]) if vocals else None
        a, b = spoken_bounds(middle_of(voice), start, end, low, (low, top)) if vocals else (start, end)
        if i and lines[i-1][1] == before and start-before < .4:  # the breath between two replaced lines belongs to them
            a = min(a, before)
        moved = vocals and not any(x <= start < y for x, y in fixed)
        return loudness(voice[inner]), rest, (a, b, voice[inner].copy()), voice_start(voice, low, start, end, before, talk) if moved else None

    def russian(line, want, voice):
        """The Russian speech as loud as wanted and on the side of the original voice."""
        path = line[2]
        sound, rate = sf.read(path, dtype='float32')
        sound = middle_of(sound) if sound.ndim > 1 else sound
        if rate != RATE:
            step = math.gcd(rate, RATE)
            sound = resample_poly(sound, RATE//step, rate//step).astype('float32')
        sound = even(promptly(sound))
        left, right = (np.sqrt((voice**2).mean(axis=0))+1e-6) if vocals else (1., 1.)
        tilt = max(.6, min(1.65, float(left/right)))**.5  # the speaker stays on his side of the picture
        sound = np.stack([sound*tilt, sound/tilt], axis=1)
        level = loudness(sound)
        if level is not None:
            sound = sound*10**(max(-30., min(30., want-level))/20)
        edge = min(len(sound)//2, int(RATE*.005))
        if edge:
            sound[:edge] *= np.linspace(0, 1, edge)[:, None]
            sound[-edge:] *= np.linspace(1, 0, edge)[:, None]
        bounds = sounding(middle_of(sound))
        return limit(sound).astype('float32'), bounds

    pool = ThreadPoolExecutor(8)  # numpy and soundfile work at the same time in several threads
    try:
        log('Выравниваю громкость реплик…')
        levels, behind, spans, begins = zip(*pool.map(original, range(len(lines)))) if lines else ((), (), (), ())
        wanted, middle = targets(levels, behind)
        speech, shifts, busy = [], [], 0.
        for i, ((start, _, _), (sound, (first, last))) in enumerate(zip(lines, pool.map(russian, lines, wanted, [voice for *_, voice in spans]))):
            at = start
            if begins[i] is not None:
                at = max(0., begins[i]-first, min(start, busy+.02-first))  # not into the end of the line before
                if at > start and at+last > (lines[i+1][0] if i+1 < len(lines) else duration):
                    at = start
                shifts.append(at-start)
            busy = max(busy, at+last)
            speech.append((round(at*RATE), sound))
        log(f'Свожу звук: реплик {len(lines)}, обычная громкость речи {middle:.0f} LUFS.')
        if any(abs(x) > .1 for x in shifts):
            log(f'Начало реплик подогнано под голос в фильме: {sum(abs(x) > .1 for x in shifts)} из {len(shifts)}.')
        words = [(a, b) for a, b, _ in spans]
        if separated and keep != 'all':
            words = [(0., duration)] if keep == 'none' else join(
                words + [(a-.1, b+.25) for a, b in said] + [(a-.25, b+.25) for a, b in talk] + [(at/RATE, (at+len(sound))/RATE) for at, sound in speech])
        size = 30*RATE

        def piece(at):
            count = min(size, total-at)
            block = read(mix, at, count)
            removed = np.zeros(count, 'float32')
            for a, b in words:
                if b+FADE < at/RATE or a-FADE > (at+count)/RATE:
                    continue
                first, last = max(0, round((a-FADE)*RATE)-at), min(count, round((b+FADE)*RATE)-at)
                if last <= first:
                    continue
                t = (np.arange(first, last)+at)/RATE
                removed[first:last] = np.maximum(removed[first:last], np.clip(np.minimum(t-(a-FADE), (b+FADE)-t)/FADE, 0, 1))
            if vocals:
                block = block-read(vocals, at, count)*removed[:, None]
            elif removed.any():
                block = block*(1-.88*removed[:, None])
            for start, sound in speech:
                first, last = max(start, at), min(start+len(sound), at+count)
                if last > first:
                    block[first-at:last-at] += sound[first-start:last-start]
            return np.clip(limit(block, .97), -1, 1)
        with sf.SoundFile(target, 'w', samplerate=RATE, channels=2, format='WAV', subtype='PCM_16') as out:
            for group in range(0, total, 8*size):  # a long film must not wait in memory
                for block in pool.map(piece, range(group, min(total, group+8*size), size)):
                    out.write(block)
    finally:
        pool.shutdown(cancel_futures=True)
        for file in (mix, vocals):
            if file:
                file.close()
        (folder/'.plain.flac').unlink(missing_ok=True)
    return separated or not heard
