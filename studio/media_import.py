"""Accept any video ffmpeg can read: what the browser and the later stages cannot use directly becomes an ordinary MP4 first."""
import hashlib
import json
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from . import ffmpeg_tools as ff
from .diagnostics import record

# Offered in the file dialog; the contents decide, not the extension.
EXTENSIONS = """mp4 m4v mov qt mkv webm avi divx wmv asf flv f4v ts m2ts mts m2t mpg mpeg mpe m1v m2v vob evo ogv ogm ogg 3gp 3g2
mxf gxf dv amv rm rmvb nut nsv y4m h264 264 h265 265 hevc ivf bik gif mjpeg mjpg wtv dvr-ms mod tod""".split()
PLAYABLE = {('.mp4', 'h264'), ('.mp4', 'hevc'), ('.mov', 'h264'), ('.mov', 'hevc'), ('.mkv', 'h264'), ('.mkv', 'hevc'), ('.webm', 'vp9')}
PLAYABLE_SOUND = {'aac', 'mp3', 'opus', 'vorbis', 'flac', 'pcm_s16le'}
CODEC_NAMES = {'h264': 'H.264', 'hevc': 'HEVC', 'av1': 'AV1', 'vp9': 'VP9', 'vp8': 'VP8', 'mpeg2video': 'MPEG-2', 'mpeg1video': 'MPEG-1', 'mpeg4': 'MPEG-4',
               'msmpeg4v3': 'DivX 3', 'wmv1': 'WMV', 'wmv2': 'WMV', 'wmv3': 'WMV', 'vc1': 'VC-1', 'prores': 'ProRes', 'theora': 'Theora', 'dnxhd': 'DNxHD', 'dvvideo': 'DV'}
LANGUAGES = {'rus': 'русская', 'ru': 'русская', 'eng': 'английская', 'en': 'английская', 'ger': 'немецкая', 'deu': 'немецкая', 'de': 'немецкая', 'fre': 'французская',
             'fra': 'французская', 'fr': 'французская', 'spa': 'испанская', 'es': 'испанская', 'ita': 'итальянская', 'it': 'итальянская', 'jpn': 'японская', 'ja': 'японская',
             'kor': 'корейская', 'ko': 'корейская', 'chi': 'китайская', 'zho': 'китайская', 'zh': 'китайская', 'ukr': 'украинская', 'uk': 'украинская', 'por': 'португальская', 'pt': 'португальская'}


class UnreadableVideo(ValueError):
    """The message tells the user what is wrong with the file."""


@dataclass(frozen=True)
class Plan:
    mode: str = ''  # '': used as it is, 'copy': new container, 'encode': new picture
    kind: str = ''  # what the file is, for people
    sound: str = ''  # which track was chosen among several
    warning: str = ''
    duration: float = 0.
    picture: int = 0
    audio: int = -1
    copy_audio: bool = False
    filters: tuple = ()
    codec: str = ''


def explain(name, detail, head=b''):
    """ffprobe's complaint in plain words."""
    # An MP4 whose index is missing was cut short; anything else under that name is not an MP4 at all.
    cut_short = 'moov atom not found' in detail and (head[4:8] in (b'ftyp', b'moov', b'mdat', b'free', b'skip', b'wide') or not head.strip(b'\0'))
    if name.lower().endswith(('.fdmdownload', '.crdownload', '.part', '.download', '.!ut', '.aria2')) or cut_short:
        return f'«{name}» скачан или записан не до конца: в нём нет данных, без которых видео не открывается. Дождитесь, пока программа загрузки закончит (и склеит видео со звуком), и выберите файл снова.'
    if 'Invalid data found' in detail or 'moov atom not found' in detail or 'could not find codec' in detail.lower():
        return f'«{name}» не похож на видео или повреждён. Проверьте, открывается ли он в обычном проигрывателе.'
    if 'Permission denied' in detail or 'No such file' in detail:
        return f'«{name}» сейчас недоступен. Возможно, его ещё записывает другая программа.'
    return f'«{name}» не удалось прочитать: {detail.strip().splitlines()[-1][:200] if detail.strip() else "причина неизвестна"}'


def plan(path):
    path = Path(path)
    stat = path.stat()
    return _plan(str(path), stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=64)
def _plan(path, size, modified):
    path = Path(path)
    name = path.name
    if not size:
        raise UnreadableVideo(f'«{name}» пустой: 0 байт.')
    result = subprocess.run([ff.FFPROBE, '-v', 'error', '-show_format', '-show_streams', '-of', 'json', str(path)],
                            capture_output=True, text=True, encoding='utf-8', errors='replace', creationflags=ff.NO_WINDOW)
    try:
        data = json.loads(result.stdout or '{}')
    except ValueError:
        data = {}
    streams = data.get('streams') or []
    if result.returncode or not streams:
        with path.open('rb') as stream:
            head = stream.read(64)
        raise UnreadableVideo(explain(name, result.stderr.replace(str(path), name), head))
    video = ff.picture_stream(streams)
    if video is None:
        if any(s['codec_type'] == 'audio' for s in streams):
            raise UnreadableVideo(f'В «{name}» только звук, без картинки. Программы загрузки часто качают видео и звук отдельно и склеивают в конце: выберите готовый файл.')
        raise UnreadableVideo(f'В «{name}» нет видео.')
    if not video.get('width') or video.get('codec_name') in (None, 'none', 'unknown'):
        raise UnreadableVideo(f'В «{name}» неизвестный видеокодек: ffmpeg не умеет его читать.')

    from shared.utils.video_decode import _build_hdr_tonemap_filter, probe_video_stream_metadata
    codec, ext, pixels = video['codec_name'], path.suffix.lower(), video.get('pix_fmt') or ''
    try:
        duration = float(data.get('format', {}).get('duration') or 0)
    except ValueError:
        duration = 0.
    colors = (probe_video_stream_metadata(str(path)) or {}) if video.get('color_transfer') in ('smpte2084', 'arib-std-b67') else {}
    interlaced = video.get('field_order') in ('tt', 'bb', 'tb', 'bt')
    square = video.get('sample_aspect_ratio') in (None, '1:1', '0:1', 'N/A')
    huge = max(video['width'], video['height']) > 4096
    filters = []
    if interlaced:
        filters.append('bwdif=mode=send_frame:deint=interlaced')
    if colors.get('needs_tonemap'):
        filters += _build_hdr_tonemap_filter(colors)
    if huge:
        filters.append("scale='min(3840,iw)':'min(3840,ih)':force_original_aspect_ratio=decrease")
    plain = not filters and square
    filters += ['scale=trunc(iw*sar/2)*2:trunc(ih/2)*2', 'setsar=1', 'format=yuv420p']

    sounds = [s for s in streams if s['codec_type'] == 'audio' and s.get('codec_name')]
    tag = lambda s: str(s.get('tags', {}).get('language', '')).lower()
    # The original voices are what gets translated: a Russian dub or a commentary is the last choice.
    order = sorted(sounds, key=lambda s: (tag(s) in ('rus', 'ru'), bool(s.get('disposition', {}).get('comment')), not s.get('disposition', {}).get('default'), s['index']))
    sound = order[0] if order else None
    note = ''
    if len(sounds) > 1:
        language = LANGUAGES.get(tag(sound), tag(sound) if tag(sound) not in ('', 'und') else '')
        note = f'Звуковых дорожек: {len(sounds)}. Взята {sounds.index(sound)+1}-я' + (f', {language}' if language else '') + '.'

    eight_bit = pixels in ('yuv420p', 'yuvj420p')
    playable = (ext, codec) in PLAYABLE and plain and (eight_bit or codec == 'hevc')
    audio_ok = sound is None or sound['codec_name'] in PLAYABLE_SOUND
    first = next(s for s in streams if s['codec_type'] == 'video')
    if playable and audio_ok and len(sounds) < 2 and first is video and duration > 0:
        mode = ''
    elif plain and ext not in ('.avi', '.divx') and ((codec == 'h264' and eight_bit) or codec == 'hevc'):
        mode = 'copy'
    else:
        mode = 'encode'
    kind = ' · '.join(dict.fromkeys((ext.lstrip('.').upper() or 'файл', CODEC_NAMES.get(codec, codec.upper())))) + (' HDR' if colors.get('needs_tonemap') else '') + (', чересстрочное' if interlaced else '')
    warning = '' if _tail_reads(path, duration) else 'Конец файла не читается: похоже, он скачан не полностью. Обработка возможна, но последние минуты могут пропасть.'
    return Plan(mode, kind, note, warning, duration, video['index'], sound['index'] if sound else -1,
                bool(sound) and sound['codec_name'] == 'aac' and int(sound.get('channels') or 2) <= 2, tuple(filters), codec)


def _tail_reads(path, duration):
    if duration < 10:
        return True
    try:
        result = subprocess.run([ff.FFMPEG, '-v', 'error', '-ss', f'{duration-5:.2f}', '-i', str(path), '-map', '0:v:0', '-frames:v', '1', '-f', 'framemd5', '-'],
                                capture_output=True, text=True, encoding='utf-8', errors='replace', creationflags=ff.NO_WINDOW, timeout=30)
    except subprocess.TimeoutExpired:
        return True  # slow to seek is not broken
    return any(line and not line.startswith('#') for line in result.stdout.splitlines())


def target_for(path, root):
    """Next to the projects and under the film's own name; the same file is never converted twice."""
    path = Path(path)
    size = path.stat().st_size
    digest = hashlib.sha256(f'1|{size}|'.encode())
    with path.open('rb') as stream:
        digest.update(stream.read(4 << 20))
        stream.seek(max(0, size-(4 << 20)))
        digest.update(stream.read())
    return Path(root) / digest.hexdigest()[:12] / f'{path.stem[:100].strip(" .") or "video"}.mp4'


def convert(path, target, chosen):
    """Generator of finished shares 0..1; the file appears only when it is complete."""
    path, target = Path(path), Path(target)
    if target.is_file():
        yield 1.
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name('.partial.mp4')
    sound = ['-map', f'0:{chosen.audio}', *(['-c:a', 'copy'] if chosen.copy_audio else ['-c:a', 'aac', '-b:a', '192k', '-ac', '2', '-af', 'aresample=async=1:first_pts=0'])] if chosen.audio >= 0 else ['-an']
    copy = ['-c:v', 'copy', *(['-tag:v', 'hvc1'] if chosen.codec == 'hevc' else [])]
    picture = ['-vf', ','.join(chosen.filters)]
    attempts = [([], copy)] if chosen.mode == 'copy' else []
    if ff.nvenc_available():
        attempts.append((['-hwaccel', 'auto'], [*picture, *ff.video_encoder(17)]))
    attempts.append(([], [*picture, '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '17', '-pix_fmt', 'yuv420p']))
    failure = ''
    try:
        for before, codec in attempts:
            args = [ff.FFMPEG, '-y', '-hide_banner', '-loglevel', 'error', '-nostdin', '-progress', 'pipe:1', '-nostats', *before, '-fflags', '+genpts', '-i', str(path),
                    '-map', f'0:{chosen.picture}', *codec, *sound, '-sn', '-dn', '-map_metadata', '-1', '-map_chapters', '-1', '-movflags', '+faststart', str(partial)]
            with tempfile.TemporaryFile('w+', encoding='utf-8', errors='replace') as complaints:
                process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=complaints, text=True, encoding='utf-8', errors='replace', creationflags=ff.NO_WINDOW)
                try:
                    for line in process.stdout:
                        if (m := re.match(r'out_time_us=(\d+)', line)) and chosen.duration:
                            yield min(.99, int(m[1])/1e6/chosen.duration)
                    process.wait()
                finally:  # also when the page is closed
                    if process.poll() is None:
                        process.kill()
                        process.wait()
                    process.stdout.close()
                complaints.seek(0)
                failure = complaints.read().strip()[-600:]
            if process.returncode == 0 and partial.is_file():
                length = ff.probe(partial)['duration']
                if length > 0 and (chosen.warning or not chosen.duration or abs(length-chosen.duration) < max(1.5, chosen.duration*.02)):
                    os.replace(partial, target)
                    record('import', 'complete', source=str(path), output=str(target), mode='copy' if codec is copy else 'encode', kind=chosen.kind)
                    yield 1.
                    return
                failure = f'длительность {length:.1f} с вместо {chosen.duration:.1f} с'
            record('import', 'attempt_failed', source=str(path), error=failure)
        raise UnreadableVideo(f'«{path.name}» не удалось подготовить: {failure.splitlines()[-1] if failure else "ffmpeg не справился"}')
    finally:
        partial.unlink(missing_ok=True)
