import json
import math
import os
import re
import subprocess
from fractions import Fraction
from pathlib import Path
from functools import lru_cache

WGP_ROOT = Path(__file__).resolve().parents[3]
FFMPEG_DIR = WGP_ROOT / "ffmpeg_bins"
FFMPEG = str(FFMPEG_DIR / "ffmpeg.exe")
FFPROBE = str(FFMPEG_DIR / "ffprobe.exe")
if FFMPEG_DIR.is_dir() and str(FFMPEG_DIR) not in os.environ.get("PATH", ""):
    os.environ["PATH"] = str(FFMPEG_DIR) + os.pathsep + os.environ.get("PATH", "")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _run(args):
    run = lambda args: subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
    proc = run(args)
    if proc.returncode != 0 and 'h264_nvenc' in args:  # a tiny picture or a busy card: the processor does it
        proc = run(_on_processor(args))
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg failed: " + proc.stderr.strip()[-600:])
    return proc


@lru_cache(maxsize=1)
def nvenc_available():
    # NVENC refuses pictures below 145x49: a smaller sample would say «no» on every card.
    result=subprocess.run([FFMPEG,'-v','error','-f','lavfi','-i','color=s=320x240:d=0.05','-frames:v','1',
                           '-c:v','h264_nvenc','-f','null','-'],capture_output=True,creationflags=NO_WINDOW)
    return result.returncode==0


def video_encoder(quality=18,preset='p4'):
    if nvenc_available():return ['-c:v','h264_nvenc','-preset',preset,'-cq',str(quality),'-b:v','0','-pix_fmt','yuv420p']
    return ['-c:v','libx264','-preset','veryfast','-crf',str(quality),'-pix_fmt','yuv420p']


def _on_processor(args):
    """The same command with video_encoder's settings for libx264."""
    at=args.index('h264_nvenc')-1
    return [*args[:at],'-c:v','libx264','-preset','veryfast','-crf',args[at+5],*args[at+8:]]


def stream_info(path):
    result=_run([FFPROBE,'-v','error','-show_streams','-of','json',str(path)])
    return json.loads(result.stdout)['streams']


def compatible_streams(paths):
    keys=('codec_type','codec_name','width','height','pix_fmt','time_base','sample_rate','channels','profile','level','r_frame_rate')
    signatures=[[(tuple(s.get(k) for k in keys)) for s in stream_info(path) if s['codec_type'] in ('video','audio')] for path in paths]
    return bool(signatures) and all(sig==signatures[0] for sig in signatures)


def picture_stream(streams):
    """The film itself, not the cover picture that some files carry as a second video."""
    return next((s for s in streams if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic")), None)


def rotation(video):
    turns = [d["rotation"] for d in video.get("side_data_list", []) if "rotation" in d] or [video.get("tags", {}).get("rotate", 0)]
    try:
        return round(float(turns[0])) % 360
    except (TypeError, ValueError):
        return 0


def probe(path):
    proc = _run([FFPROBE, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)])
    data = json.loads(proc.stdout)
    video = picture_stream(data["streams"])
    if video is None:
        raise RuntimeError("В файле нет видео.")
    num, den = (video.get("avg_frame_rate") or "25/1").split("/")
    fps = float(num) / float(den) if float(den) else 25.0
    nominal_num,nominal_den=(video.get('r_frame_rate') or '25/1').split('/')
    # ffmpeg turns phone clips upright while decoding, so their sides are swapped too.
    width, height = int(video["width"]), int(video["height"])
    if rotation(video) % 180 == 90:
        width, height = height, width
    return {
        "duration": float(data["format"].get("duration", 0.0)),
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "nominal_fps":float(nominal_num)/max(1,float(nominal_den)),
        "has_audio": any(s["codec_type"] == "audio" for s in data["streams"]),
    }


class VideoReader:
    """Decode by timestamp into CFR frames, including variable-rate phone clips."""
    def __init__(self,source,start,duration,fps,width,height):
        self.width,self.height=width,height
        args=[FFMPEG,'-hide_banner','-loglevel','error','-ss',str(start),'-i',str(source),'-an',
              '-vf',f'fps={fps}','-t',str(duration),'-pix_fmt','bgr24','-f','rawvideo','pipe:1']
        self.process=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,creationflags=NO_WINDOW)

    def read(self):
        import numpy as np
        size=self.width*self.height*3
        raw=self.process.stdout.read(size)
        if len(raw)!=size:return False,None
        return True,np.frombuffer(raw,dtype='uint8').reshape(self.height,self.width,3).copy()

    def release(self):
        self.process.stdout.close()
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=5)
        self.process.stderr.close()


def normalize(src, out_video, out_audio, max_height=480, has_audio=True, duration=0.0):
    scale = f"scale=-2:'min({max_height},ih)'"
    _run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-map", "0:v:0", "-map", "0:a:0?",
          "-vf", scale, *video_encoder(22),
          "-c:a", "aac", "-b:a", "160k", str(out_video)])
    if has_audio:
        _run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000",
              "-c:a", "pcm_s16le", str(out_audio)])
    else:
        _run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
              "-t", f"{max(duration, 0.1):.3f}", "-c:a", "pcm_s16le", str(out_audio)])


def detect_cuts(video, threshold):
    proc = subprocess.run([FFMPEG, "-hide_banner", "-i", str(video), "-an", "-filter:v",
                           f"select='gt(scene,{threshold})',showinfo", "-f", "null", "-"],
                          capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
    times = [float(t) for t in re.findall(r"pts_time:([0-9.]+)", proc.stderr)]
    return sorted({round(t, 3) for t in times if t > 0})


def build_scenes(cuts, duration, min_len=1.0, max_len=8.0):
    bounds = [0.0] + [c for c in cuts if 0 < c < duration] + [round(duration, 3)]
    scenes = []
    for start, end in zip(bounds, bounds[1:]):
        if scenes and end - start < min_len:
            scenes[-1] = (scenes[-1][0], end)
        else:
            scenes.append((start, end))
    windows = []
    for start, end in scenes:
        length = end - start
        count = max(1, math.ceil(length / max_len - 1e-9))
        step = length / count
        for i in range(count):
            windows.append((round(start + i * step, 3), round(start + (i + 1) * step, 3)))
    return scenes, windows


def cut_audio(src, start, duration, out_wav, rate=24000):
    _run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{max(0.0, start):.3f}", "-t", f"{max(0.1, duration):.3f}",
          "-i", str(src), "-ar", str(rate), "-ac", "1", "-c:a", "pcm_s16le", str(out_wav)])
    return out_wav


def concat_clips(paths, out_mp4):
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        list_file = Path(tmp) / "parts.txt"
        _concat(list(paths), list_file, out_mp4)
    return out_mp4


def cut_clip(video, start, end, out_mp4, width, height):
    _run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", str(video),
          "-vf", f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1",
          "-an", *video_encoder(), str(out_mp4)])
    return out_mp4


def original_sound(source, target, duration, rate, level):
    """The film's sound in stereo from the first moment to the last. ffmpeg's own mono to stereo would be 3 dB quieter."""
    channels = next((int(s.get('channels') or 2) for s in stream_info(source) if s['codec_type'] == 'audio'), 2)
    stereo = 'pan=stereo|c0=c0|c1=c0,' if channels == 1 else ''
    _run([FFMPEG, '-y', '-hide_banner', '-loglevel', 'error', '-nostdin', '-i', str(source), '-map', '0:a:0',
          '-af', f'{stereo}aresample={rate}:async=1:first_pts=0,volume={level},apad', '-t', f'{duration:.3f}', '-ac', '2', '-ar', str(rate), '-sample_fmt', 's16', str(target)])
    return target


COMMON_RATES = (24000/1001, 24, 25, 30000/1001, 30, 50, 60000/1001, 60)


def film_rate(info):
    """The frame rate a television expects: 24.949 measured in a 25 fps file is 25. Returns (text for ffmpeg, number)."""
    wanted = info.get('nominal_fps') or info['fps']
    if not 5 <= wanted <= 121 or abs(wanted-info['fps']) > info['fps']*.05:
        wanted = info['fps']
    wanted = min(60, max(5, wanted))
    near = min(COMMON_RATES, key=lambda rate: abs(rate-wanted))
    rate = near if abs(near-wanted) < .02*wanted else wanted
    exact = Fraction(rate).limit_denominator(1001)
    if near == rate and near not in (24, 25, 30, 50, 60):
        exact = Fraction(round(rate*1.001)*1000, 1001)
    return f'{exact.numerator}/{exact.denominator}', float(exact)


def film_size(width, height):
    """Not above Full HD, sides divisible by two: every television and phone plays it."""
    scale = min(1, 1920/max(width, height), 1088/min(width, height))
    return tuple(max(2, round(side*scale/2)*2) for side in (width, height))


def _progress(args, duration, on_progress):
    """Run ffmpeg and report finished seconds; an exception in on_progress stops it."""
    import tempfile
    with tempfile.TemporaryFile('w+', encoding='utf-8', errors='replace') as complaints:
        process = subprocess.Popen([FFMPEG, '-y', '-hide_banner', '-loglevel', 'error', '-nostdin', '-progress', 'pipe:1', '-nostats', *args],
                                   stdout=subprocess.PIPE, stderr=complaints, text=True, encoding='utf-8', errors='replace', creationflags=NO_WINDOW)
        try:
            for line in process.stdout:
                if m := re.match(r'out_time_us=(\d+)', line):
                    if on_progress:
                        on_progress(min(duration, int(m[1])/1e6))
            process.wait()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stdout.close()
        complaints.seek(0)
        text = complaints.read().strip()
    if process.returncode:
        raise RuntimeError(text[-1500:] or 'ffmpeg не смог собрать фильм.')


def film_encoder(fps, seconds=0, gpu=True):
    """H.264 that plays from a USB stick: a key frame every second makes rewinding work, the limited bitrate suits slow players.

    A usual (FAT32) stick takes no file above 4 GB, so a long film gets a lower ceiling."""
    gop = str(max(1, round(fps)))
    ceiling = int(max(2500, min(20000, 3.8e9*8/1000/max(seconds, 1)-200)))
    limits = ['-maxrate', f'{ceiling}k', '-bufsize', f'{ceiling}k', '-g', gop, '-bf', '2', '-profile:v', 'high', '-pix_fmt', 'yuv420p']
    if gpu:
        return ['-c:v', 'h264_nvenc', '-preset', 'p3', '-rc', 'vbr', '-cq', '25', '-b:v', '0', '-forced-idr', '1', '-strict_gop', '1', *limits]
    return ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-keyint_min', gop, '-sc_threshold', '0', '-flags', '+cgop', *limits]


KEY_GAP = 8.  # seconds between key frames: films from the internet have five to seven


def plays_everywhere(source, seconds=0):
    """The picture is already what a television expects and can go into the film as it is. seconds: look only at the beginning."""
    info = Path(source).stat()
    return _plays_everywhere(str(source), info.st_size, info.st_mtime_ns, seconds)


@lru_cache(maxsize=32)
def _plays_everywhere(source, size, _, seconds):
    try:
        info, video = probe(source), picture_stream(stream_info(source))
        rate, fps = film_rate(info)
        number = lambda key: float(video.get(key) or 0)
        if (video['codec_name'] != 'h264' or video.get('profile') not in ('Constrained Baseline', 'Main', 'High') or not 0 < number('level') <= 42
                or video.get('pix_fmt') != 'yuv420p' or video.get('field_order', 'progressive') not in ('progressive', 'unknown') or rotation(video)
                or video.get('sample_aspect_ratio', '1:1') not in ('1:1', '0:1') or film_size(info['width'], info['height']) != (info['width'], info['height'])
                or size > 3.7e9 or size*8/max(info['duration'], 1) > 2e7):
            return False
        rows = _run([FFPROBE, '-v', 'error', '-select_streams', str(video['index']), *(['-read_intervals', f'%+{seconds}'] if seconds else []),
                     '-show_entries', 'packet=pts_time,flags', '-of', 'csv=p=0', source]).stdout.split()
        frames = sorted((float(row.split(',')[0]), 'K' in row.split(',')[1]) for row in rows)
    except (RuntimeError, OSError, ValueError, KeyError, IndexError):
        return False
    if len(frames) < 2 or not frames[0][1] or abs(frames[0][0]) > .02:
        return False
    end = frames[-1][0] if seconds else info['duration']
    keys = [at for at, key in frames if key]
    # Every frame in its place: a drifting picture would leave the new sound behind.
    return (all(abs(at-i/fps) < .003 for i, (at, _) in enumerate(frames)) and end-frames[-1][0] < .5
            and max(b-a for a, b in zip(keys, [*keys[1:], frames[-1][0]])) <= KEY_GAP)


def render_film(source, parts, audio, output, on_progress=None):
    """The whole film with one continuous soundtrack, so picture and sound cannot drift apart. Returns how the picture was made.

    parts: (start, end, replacement clip or None) covering the film without gaps. A picture nobody has changed is taken as it is;
    otherwise the video card encodes it, and the processor only when the card cannot."""
    if len(parts) == 1 and not parts[0][2] and plays_everywhere(source):
        picture = picture_stream(stream_info(source))['index']
        _progress(['-i', str(source), '-i', str(audio), '-map', f'0:{picture}', '-c:v', 'copy', *FILM_SOUND, '-t', f'{parts[0][1]:.6f}', *FILM_FILE, str(output)],
                  parts[0][1], on_progress)
        return 'copy'
    if nvenc_available():
        try:
            _encode_film(source, parts, audio, output, on_progress, True)
            return 'gpu'
        except RuntimeError as exc:
            if type(exc) is not RuntimeError:  # stopped by the user
                raise
            from .diagnostics import record  # it needs this module itself
            record('assemble', 'gpu_failed', error=str(exc)[-600:])
    _encode_film(source, parts, audio, output, on_progress, False)
    return 'cpu'


FILM_SOUND = ['-map', '1:a:0', '-c:a', 'aac', '-profile:a', 'aac_low', '-b:a', '192k', '-ar', '48000', '-ac', '2']
FILM_FILE = ['-map_metadata', '-1', '-map_chapters', '-1', '-sn', '-dn', '-video_track_timescale', '90000', '-movflags', '+faststart', '-brand', 'mp42']


def _together(jobs, on_progress, workers=4):
    """Several short pieces at once: starting ffmpeg takes longer than encoding a scene. jobs: (arguments, seconds)."""
    from concurrent.futures import ThreadPoolExecutor, wait
    from threading import Event
    finished, stop = [0.]*len(jobs), Event()

    def run(i):
        def note(done):
            if stop.is_set():
                raise RuntimeError('Сборка остановлена.')
            finished[i] = done
        note(0.)
        _progress(jobs[i][0], jobs[i][1], note)
        finished[i] = jobs[i][1]
    with ThreadPoolExecutor(workers) as pool:
        waiting = {pool.submit(run, i) for i in range(len(jobs))}
        try:
            while waiting:
                done, waiting = wait(waiting, timeout=.3, return_when='FIRST_EXCEPTION')
                for future in done:
                    future.result()
                if on_progress:
                    on_progress(sum(finished))  # here, not in the threads: it may stop everything
        except BaseException:
            stop.set()
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def _encode_film(source, parts, audio, output, on_progress, gpu):
    import tempfile
    info = probe(source)
    rate, fps = film_rate(info)
    width, height = film_size(info['width'], info['height'])
    total = parts[-1][1]
    frames = max(1, round(total*fps))
    fit = f'scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,crop={width}:{height},setsar=1,fps={rate}'
    hold = 'tpad=stop=-1:stop_mode=clone'
    colours = ['-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709'] if min(width, height) >= 700 else []
    finish = [*colours, *FILM_SOUND, '-frames:v', str(frames), '-t', f'{frames/fps:.6f}', *FILM_FILE, str(output)]
    picture = picture_stream(stream_info(source))['index']
    piece = video_encoder(12, 'p1') if gpu else ['-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '12', '-pix_fmt', 'yuv420p']
    first = .5  # the share of the first of two passes
    with tempfile.TemporaryDirectory() as tmp:
        if len(parts) == 1:
            chosen = parts[0][2]
            args = ['-i', str(chosen or source), '-i', str(audio), '-map', '0:v:0' if chosen else f'0:{picture}', '-vf', f'{fit},{hold},setpts=N/({rate})/TB']
        else:
            listing, jobs = [], []
            for i, (start, end, clip) in enumerate(parts):  # exact frame numbers: rounding must not add up over a hundred scenes
                count = round(end*fps)-round(start*fps)
                if count < 1:
                    continue
                path = Path(tmp)/f'{i:04d}.mp4'
                where = ['-i', str(clip), '-map', '0:v:0'] if clip else ['-ss', f'{round(start*fps)/fps:.6f}', '-i', str(source), '-map', f'0:{picture}']
                jobs.append(([*where, '-vf', f'{fit},{hold}', '-an', '-frames:v', str(count), *piece, '-video_track_timescale', '90000', str(path)], end-start))
                listing.append(path)
            _together(jobs, (lambda done: on_progress(done*first)) if on_progress else None)
            text = Path(tmp)/'parts.txt'
            text.write_text(''.join(f"file '{path.as_posix()}'\n" for path in listing), encoding='utf-8')
            args = ['-f', 'concat', '-safe', '0', '-i', str(text), '-i', str(audio), '-map', '0:v:0', '-vf', f'setpts=N/({rate})/TB,{hold}']
        share = (lambda done: on_progress(done if len(parts) == 1 else total*first+done*(1-first))) if on_progress else None
        _progress([*args, '-r', rate, *film_encoder(fps, total, gpu), *finish], total, share)


def replace_audio(video, audio, output):
    duration = probe(video)['duration']
    _run([FFMPEG,'-y','-hide_banner','-loglevel','error','-i',str(video),'-i',str(audio),
          '-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac','-b:a','192k','-af','apad',
          '-t',str(duration),str(output)])
    return output


def fit_video_audio(video,audio,duration,output,fps):
    actual = probe(video)['duration']
    ratio = duration/max(.01,actual)
    _run([FFMPEG,'-y','-hide_banner','-loglevel','error','-i',str(video),'-i',str(audio),
          '-map','0:v:0','-map','1:a:0','-vf',f'setpts={ratio:.9f}*(PTS-STARTPTS)',
          '-r',str(fps),*video_encoder(),
          '-c:a','aac','-af','apad','-t',str(duration),str(output)])
    return output


def _concat(paths, list_file, out_mp4):
    paths=[Path(path).resolve() for path in paths]
    list_file.write_text("".join(f"file '{p.as_posix()}'\n" for p in paths), encoding="utf-8")
    copy=compatible_streams(paths)
    _run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(list_file),
          *(['-c','copy'] if copy else [*video_encoder(),'-c:a','aac']),'-movflags','+faststart', str(out_mp4)])


def audio_duration(path):
    proc = _run([FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)])
    return float(proc.stdout.strip() or 0.0)


def atempo_to_fit(src, target_seconds, out_wav):
    """Fit a line to its slot; preserve natural speed when the line is shorter."""
    length = audio_duration(src)
    if length <= 0 or target_seconds <= 0:
        _run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-c:a", "pcm_s16le", str(out_wav)])
        return out_wav
    if length <= target_seconds:
        _run([FFMPEG,'-y','-hide_banner','-loglevel','error','-i',str(src),'-af','apad',
              '-t',str(target_seconds),'-c:a','pcm_s16le',str(out_wav)])
        return out_wav
    tempos, ratio = [], max(0.1, length / target_seconds)
    value = ratio
    while value > 2.0:
        tempos.append("atempo=2.0")
        value /= 2.0
    while value < 0.5:
        tempos.append("atempo=0.5")
        value /= 0.5
    tempos.append(f"atempo={value:.4f}")
    _run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-filter:a", ",".join(tempos),
          "-c:a", "pcm_s16le", str(out_wav)])
    return out_wav


def _speech_bounds(src):
    """Decoded audio with the first and last sample of its speech, or None for silence."""
    import numpy as np
    import soundfile as sf
    audio,rate=sf.read(src,dtype='float32')
    mono=audio.mean(axis=1) if audio.ndim>1 else audio
    block=max(1,rate//50)
    energy=np.array([np.sqrt(np.mean(mono[i:i+block]**2)) for i in range(0,len(mono),block)])
    if not len(energy) or energy.max()<.001:return audio,rate,None
    active=np.where(energy>max(.0005,float(energy.max())*.025))[0]
    first=np.where(energy>float(energy.max())*.06)[0][0]  # a long breath before the first word would make the line late
    start=max(0,first*block-round(rate*.06))
    end=min(len(audio),(active[-1]+1)*block+round(rate*.08))
    return audio,rate,(start,end)


def speech_length(src,hollow=.0056):
    """Seconds of speech. A take that is nearly silent (below -45 dB all along) says nothing and counts as zero."""
    audio,rate,bounds=_speech_bounds(src)
    if bounds is None:return 0.0
    block=max(1,rate//50)
    mono=audio.mean(axis=1) if audio.ndim>1 else audio
    if max(float((mono[i:i+block]**2).mean())**.5 for i in range(bounds[0],bounds[1],block))<hollow:return 0.0
    return (bounds[1]-bounds[0])/rate


def fit_speech(src,target_seconds,out_wav):
    """Remove codec prefill silence before changing the actual speaking rate."""
    import soundfile as sf
    audio,rate,bounds=_speech_bounds(src)
    if bounds is None:raise RuntimeError('Синтезатор вернул тишину вместо речи.')
    start,end=bounds
    temporary=Path(out_wav).with_suffix('.trim.wav')
    try:
        sf.write(temporary,audio[start:end],rate,subtype='PCM_16')
        return atempo_to_fit(temporary,target_seconds,out_wav)
    finally:temporary.unlink(missing_ok=True)


def mix_lines(duration, items, out_wav, rate=44100):
    """items: [(wav_path, start_seconds)] placed on a silent track of the given duration.

    Mixed in memory: a film has hundreds of lines, more than one Windows command line can hold.
    """
    import tempfile
    import numpy as np
    import soundfile as sf
    track=np.zeros(max(1,round(max(.1,duration)*rate)),dtype='float32')
    with tempfile.TemporaryDirectory() as tmp:
        for path,start in items:
            if sf.info(str(path)).samplerate!=rate:
                converted=Path(tmp)/'line.wav'
                _run([FFMPEG,'-y','-hide_banner','-loglevel','error','-i',str(path),'-ar',str(rate),'-ac','1','-c:a','pcm_s16le',str(converted)])
                path=converted
            line,_=sf.read(str(path),dtype='float32')
            if line.ndim>1:line=line.mean(axis=1)
            at=max(0,round(start*rate))
            line=line[:max(0,len(track)-at)]
            track[at:at+len(line)]+=line
    peak=float(abs(track).max())
    if peak>.99:track*=.99/peak
    sf.write(str(out_wav),track,rate,subtype='PCM_16')
    return out_wav


def extract_frame(video, at, out_png):
    _run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{max(0.0, at):.3f}", "-i", str(video),
          "-frames:v", "1", str(out_png)])
    return out_png
