import hashlib
import json
import re
import math
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from functools import lru_cache

from . import ffmpeg_tools as ff
from . import media_import
from .ffmpeg_tools import WGP_ROOT
from .diagnostics import record

OUTPUTS_DIR = WGP_ROOT / "outputs"
PROJECTS_DIR = OUTPUTS_DIR / "scene_studio"
TEMP_FOLDERS = ("frames",'musetalk_tmp','voice_tmp')
TEMP_SUFFIXES = (".tmp", ".part", ".lock")
VIDEO_RESOLUTIONS = {"480p (832×480)": "832x480", "360p (640×368)": "640x368"}
SWAP_MODELS = {
    "qwen_photo": {"model_type": "qwen_image_21_7B", "resolution": "1024x1024"},
    "viggle_image_swap": {"model_type": "qwen_image_21_viggle_image_swap_7B", "resolution": "1024x1024"},
    "minimax_h3_image": {"model_type": "minimax_h3_image_pruned", "resolution": "2720x1536"},
}
SWAP_PROMPT = ("Replace the person in image 1 with the character from image 2. Keep everything else exactly as in "
               "image 1: the pose, expression, framing, background and lighting.")


def temp_files(folder):
    folder = Path(folder)
    found = []
    for name in TEMP_FOLDERS:
        path = folder / name
        if path.is_dir():
            found += [p for p in path.rglob("*") if p.is_file()]
    if folder.is_dir():
        found += [p for p in folder.iterdir() if p.is_file() and p.suffix in TEMP_SUFFIXES]
    return found


def temp_summary(folder):
    files = temp_files(folder)
    return len(files), sum(p.stat().st_size for p in files if p.exists())


def clean_temp(folder):
    files = temp_files(folder)
    freed = 0
    for path in files:
        try:
            freed += path.stat().st_size
            path.unlink()
        except OSError:
            pass
    for name in TEMP_FOLDERS:
        path = Path(folder) / name
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
    return len(files), freed


def import_needed(video):
    """True while an uploaded file cannot be worked on yet: it has to be converted first, or it cannot be read at all."""
    if not video or Path(video).resolve().is_relative_to(PROJECTS_DIR.resolve()):
        return False
    try:
        # A project begun with this very file goes on with it.
        return bool(media_import.plan(video).mode) and not (project_path(video)/'manifest.json').is_file()
    except media_import.UnreadableVideo:
        return True
    except OSError:
        return False


def project_path(source):
    """Folder of the project of a video, whether or not it exists yet."""
    source = Path(source)
    stat = source.stat()
    bindings=PROJECTS_DIR/'source_bindings.json'
    if bindings.is_file():
        try:
            identity=source_identity(str(source.resolve()),stat.st_size,stat.st_mtime_ns)
            folder=Path(json.loads(bindings.read_text(encoding='utf-8')).get(identity,''))
            if folder.resolve().is_relative_to(PROJECTS_DIR.resolve()) and (folder/'manifest.json').is_file():return folder
        except (OSError,ValueError,TypeError):pass
    key = f"{source.resolve()}|{stat.st_size}|{int(stat.st_mtime)}"
    tag = hashlib.sha1(key.encode("utf-8")).hexdigest()[:8]
    return PROJECTS_DIR / f"{source.stem}_{tag}"


def project_dir_for(source):
    folder = project_path(source)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


@lru_cache(maxsize=64)
def source_identity(path,size,modified):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def bind_source(folder,source):
    folder=Path(folder).resolve()
    if not folder.is_relative_to(PROJECTS_DIR.resolve()) or not (folder/'manifest.json').is_file():
        raise ValueError('Выберите существующий проект Translation Studio.')
    source=Path(source).resolve()
    stat=source.stat()
    target=PROJECTS_DIR/'source_bindings.json'
    data=json.loads(target.read_text(encoding='utf-8')) if target.is_file() else {}
    data[source_identity(str(source),stat.st_size,stat.st_mtime_ns)]=str(folder)
    temporary=target.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(temporary,target)
    record('project_open','bound',project=str(folder),source=str(source))


def project_choices():
    choices=[]
    for path in PROJECTS_DIR.glob('*/manifest.json'):
        try:
            data=json.loads(path.read_text(encoding='utf-8'))
            duration=data.get('probe',{}).get('duration',0)
            choices.append((path.stat().st_mtime_ns,f'{path.parent.name} · {duration:.1f} с',str(path.parent.resolve())))
        except (OSError,ValueError,TypeError):continue
    return [(label,value) for _,label,value in sorted(choices,reverse=True)]


def store_asset(manifest, source):
    source = Path(source)
    if not source.is_file():
        raise ValueError('Файл материала больше не доступен. Загрузите его повторно.')
    digest = hashlib.sha256()
    with source.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    assets = manifest.folder / 'assets'
    assets.mkdir(exist_ok=True)
    target = assets / (digest.hexdigest()[:20] + source.suffix.lower())
    if not target.exists():
        shutil.copyfile(source, target)
    return str(target)


def trim_source(source, start, end):
    from shared.gradio.gradio_frontend_patch import _trim_video_sync
    source = Path(source)
    info = ff.probe(source)
    start, end = float(start), float(end)
    if not all(math.isfinite(v) for v in (start,end)) or start < 0 or end <= start or start >= info['duration']:
        raise ValueError('Укажите диапазон: 0 ≤ начало < конец ≤ длительность видео.')
    end = min(end, info['duration'])
    clips = PROJECTS_DIR / '_clips'
    clips.mkdir(parents=True, exist_ok=True)
    output = clips / f'clip_{uuid.uuid4().hex}.mp4'
    record('precise_trim','start',source=str(source),source_duration=info['duration'],start=start,end=end)
    try:
        _trim_video_sync(source, output, start, end)
        actual = ff.probe(output)['duration']
        if abs(actual-(end-start)) > max(0.15,2/max(1,info['fps'])):
            raise RuntimeError(f'Длительность результата {actual:.3f} с не совпала с диапазоном {end-start:.3f} с.')
    except Exception:
        output.unlink(missing_ok=True)
        raise
    record('precise_trim','complete',source=str(source),output=str(output),start=start,end=end,duration=actual)
    return str(output)


class Manifest:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.path = self.folder / "manifest.json"
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {"stages": {}, "scenes": []}

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def done(self, stage):
        return bool(self.data["stages"].get(stage, {}).get("done"))

    def mark(self, stage, **info):
        self.data["stages"][stage] = {"done": True, "at": time.strftime("%Y-%m-%d %H:%M:%S"), **info}
        self.save()


def stage_normalize(manifest, source, log, max_height=480):
    info = ff.probe(source)
    record('analysis_source','verified',project=str(manifest.folder),source=str(source),duration=info['duration'])
    if manifest.done("normalize"):
        if abs(manifest.data.get('probe',{}).get('duration',-1) - info['duration']) > 0.15:
            raise RuntimeError('Источник изменился: сохранённые сцены относятся к другой длительности. Загрузите текущий фрагмент заново.')
        log("Стадия 1 уже выполнена, пропускаю.")
        return
    video = manifest.folder / "01_video_480p.mp4"
    audio = manifest.folder / "01_audio_16k.wav"
    log("Стадия 1: нормализация видео и извлечение аудио…")
    ff.normalize(source, video, audio, max_height=max_height, has_audio=info["has_audio"], duration=info["duration"])
    manifest.data["source"] = str(source)
    manifest.data["probe"] = info
    manifest.data["video"] = str(video)
    manifest.data["audio"] = str(audio)
    manifest.mark("normalize", height=min(max_height, info["height"]))
    log(f"Стадия 1 готова: {info['duration']:.1f} с, исходник {info['width']}x{info['height']}.")


def stage_transcribe(manifest, transcriber, log):
    if manifest.done("transcribe"):
        log("Распознавание речи уже выполнено, пропускаю.")
        return
    import whisper
    log("Стадия 1б: распознавание речи по всему аудио (язык и реплики)…")
    audio = whisper.load_audio(manifest.data["audio"])
    language, segments = transcriber.transcribe(audio)
    manifest.data["language"] = language
    manifest.data["segments"] = segments
    manifest.mark("transcribe", language=language, segments=len(segments))
    log(f"Стадия 1б готова: язык видео — {language}, реплик: {len(segments)}.")


def stage_scenes(manifest, threshold, log):
    if manifest.done("scenes"):
        log("Стадия 2 уже выполнена, пропускаю.")
        return
    log(f"Стадия 2: поиск границ сцен (порог {threshold})…")
    duration = manifest.data["probe"]["duration"]
    cuts = ff.detect_cuts(manifest.data["video"], threshold)
    # A spoken sentence must not be assigned to one scene and truncated by
    # that scene's end when a visual cut falls in the middle of the sentence.
    segments = manifest.data.get('segments',[])
    cuts = [cut for cut in cuts if not any(seg['start'] < cut < seg['end'] for seg in segments)]
    scenes, windows = ff.build_scenes(cuts, duration)
    language = manifest.data.get("language", "unknown")
    segments = manifest.data.get("segments", [])
    manifest.data["scenes"] = []
    for index, (start, end) in enumerate(scenes, 1):
        parts = [w for w in windows if start <= w[0] < end - 1e-6]
        inside = [s for s in segments if start <= (s["start"] + s["end"]) / 2 < end]
        speech = sum(s["end"] - s["start"] for s in inside)
        manifest.data["scenes"].append({
            "id": index, "start": start, "end": end, "length": round(end - start, 2),
            "windows": [{"start": w[0], "end": w[1]} for w in parts],
            "language": language if speech >= 2.0 else "нет речи",
            "segments": inside,
        })
    manifest.mark("scenes", count=len(scenes), threshold=threshold)
    log(f"Стадия 2 готова: {len(scenes)} сцен, {len(windows)} окон для генерации.")


def stage_people(manifest, vision, log):
    if manifest.done("people"):
        log("Описание персонажей уже выполнено, пропускаю.")
        return
    from PIL import Image
    frames = manifest.folder / "frames"
    frames.mkdir(exist_ok=True)
    previews = manifest.folder / "preview"
    previews.mkdir(exist_ok=True)
    total = len(manifest.data["scenes"])
    for i, scene in enumerate(manifest.data["scenes"], 1):
        if scene.get("people_done"):
            log(f"Персонажи: готово {i}/{total} сцен (сохранённый результат).")
            continue
        log(f"Персонажи: готово {i-1}/{total} сцен; анализирую сцену {i}…")
        middle = (scene["start"] + scene["end"]) / 2
        png = ff.extract_frame(manifest.data["video"], middle, frames / f"scene_{scene['id']:03d}.png")
        # Keep one lightweight, user-visible storyboard frame in outputs. The
        # larger working frames remain disposable cache and are cleaned later.
        shutil.copyfile(png, previews / f"scene_{scene['id']:03d}.png")
        with Image.open(png) as image:
            people = vision.describe_people(image.convert("RGB"))
        scene.update(people=people.get("people"), characters=people.get("characters", []), people_done=True)
        manifest.save()
        log(f"Персонажи: готово {i}/{total} сцен.")
    manifest.mark("people", scenes=total)
    log("Стадия 3б готова: персонажи по сценам.")


UNTRANSLATED = 'Не переведено: впишите перевод'
WEAK_TRANSLATION = 'Остались непереведённые слова'


def usable_translation(value):
    """Imperfect but speakable Russian: better in the table with a mark than an empty line."""
    return bool(re.search(r'[А-Яа-яЁё]', value) and not re.search(r'[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\u0600-\u06ff]', value))


def line_genders(manifest, scene, cache):
    """Who speaks each line, from the pitch of its voice sample: Russian verbs depend on it."""
    from .acceleration import voice_gender
    voices, result = available_voices(manifest), []
    tags = {'ж': 'ж', 'м': 'м', 'д': ''}  # a child's voice does not tell a boy from a girl
    for segment in scene['segments']:
        key = segment.get('voice_override') or (f'MANUAL_S{scene["id"]:02d}' if scene.get('voice_sample') else segment.get('speaker'))
        known = voices.get(key, {}).get('kind')
        if known in tags:
            result.append(tags[known])
            continue
        sample = voices.get(key, {}).get('sample') or segment.get('original_voice_sample')
        if sample not in cache:
            cache[sample] = voice_gender(sample) if sample else ''
        result.append(cache[sample])
    return result


def untranslated(scene):
    """Lines of a scene that have no Russian text yet."""
    ru = scene.get('ru') or []
    return sum(1 for i in range(len(scene.get('segments', []))) if i >= len(ru) or not str(ru[i] or '').strip())


def translation_leftovers(manifest, scene_ids):
    """Lines that are still empty or only partly Russian."""
    return sum(1 for s in manifest.data['scenes'] if s['id'] in scene_ids for g in s.get('segments', []) if g.get('translation_warning'))


def stage_translate(manifest, vision, scene_ids, log, redo=''):
    """Translate what is missing. redo: 'weak' also repeats the marked lines, 'all' every line; old text stays until a better one is ready.

    A line the model cannot translate never stops the others: it is marked for the user."""
    from .models import TranslationResponseError,validate_russian_lines
    from collections import deque
    selected = [s for s in manifest.data["scenes"] if s["id"] in scene_ids and s.get("segments")]
    if not selected:
        raise RuntimeError("Нет выбранных сцен с распознанной речью. Сначала запустите анализ.")
    def waiting(scene):
        ru=scene.get('ru') or []
        return [i for i,g in enumerate(scene['segments']) if redo=='all' or i>=len(ru) or not str(ru[i]).strip() or (redo=='weak' and g.get('translation_warning'))]
    total=sum(len(scene['segments']) for scene in selected)
    completed=total-sum(len(waiting(scene)) for scene in selected)
    max_lines,max_chars=getattr(vision,'batch_lines',4),getattr(vision,'batch_chars',280)
    voices={}
    succeeded=failed=0
    for scene in selected:
        queue=waiting(scene)
        if not queue:
            log(f'Перевод: готово {completed}/{total} реплик (сохранённый результат).')
            continue
        texts = [s["text"] for s in scene["segments"]]
        translated=([str(v or '').strip() for v in scene.get('ru') or []]+['']*len(texts))[:len(texts)]
        pending=deque(queue)
        genders=line_genders(manifest,scene,voices) if getattr(vision,'uses_gender',False) else None
        single=set()
        attempts={}
        rejected={}
        def checkpoint():
            scene['ru']=list(translated)
            scene['ru_done']=all(translated)
            manifest.save()
            write_srt(manifest,manifest.data['scenes'])
        def accept(index,value,warning=''):
            if translated[index]!=value:invalidate_dub(manifest,scene)
            translated[index]=value
            if warning:scene['segments'][index]['translation_warning']=warning
            else:scene['segments'][index].pop('translation_warning',None)
        while pending:
            check_cancelled()
            indices=[pending.popleft()]
            size=len(texts[indices[0]])
            while pending and len(indices)<max_lines and indices[0] not in single and pending[0] not in single and pending[0]==indices[-1]+1 and size+len(texts[pending[0]])<=max_chars:
                indices.append(pending.popleft())
                size+=len(texts[indices[-1]])
            log(f'Перевод: готово {completed}/{total} реплик; S{scene["id"]:02d}, реплики {indices[0]+1}–{indices[-1]+1}…')
            chunk=[texts[i] for i in indices]
            if hasattr(vision,'set_context'):
                first=indices[0]
                extra={}
                if genders:extra['genders']=[genders[i] for i in indices]
                if len(indices)==1 and rejected.get(first):
                    words=re.findall(r'[A-Za-z]{2,}',rejected[first])
                    if words:extra['remark']='Слова '+', '.join(dict.fromkeys(words))+' тоже переведи или запиши кириллицей.'
                vision.set_context(language=manifest.data.get('language','en'),before=' / '.join(texts[max(0,first-3):first]),
                                   after=texts[indices[-1]+1] if indices[-1]+1<len(texts) else '',**extra)
            answers=['']*len(indices)
            try:
                values=validate_russian_lines(chunk,vision.translate_lines(chunk))
            except TranslationResponseError as exc:
                values=(list(exc.partial)+['']*len(indices))[:len(indices)]
                answers=(list(exc.rejected)+['']*len(indices))[:len(indices)]
                if len(indices)>1:log('Часть реплик переведена не полностью: повторю по одной.')
            for index,value,answer in zip(indices,values,answers):
                if value:
                    accept(index,value)
                    completed+=1
                    succeeded+=1
                    continue
                if answer and usable_translation(answer):rejected[index]=answer
                if len(indices)==1:attempts[index]=attempts.get(index,0)+1
                single.add(index)
            missing=[i for i,value in zip(indices,values) if not value and attempts.get(i,0)<2]
            for index in (i for i,value in zip(indices,values) if not value and attempts.get(i,0)>=2):
                failed+=1
                record('translation','line_failed',project=str(manifest.folder),scene=scene['id'],line=index+1,text=texts[index],answer=rejected.get(index,''))
                if translated[index]:pass  # an older translation is better than none
                elif rejected.get(index):accept(index,rejected[index],WEAK_TRANSLATION)
                else:scene['segments'][index]['translation_warning']=UNTRANSLATED
                completed+=1
                log(f'Перевод: реплика {index+1} не далась, отмечу её для проверки и продолжу.')
                if not succeeded and failed>=5:
                    checkpoint()
                    raise RuntimeError('Переводчик не справился ни с одной репликой. Выберите другой в разделе «Настройки моделей» и повторите шаг 1.')
            pending.extendleft(reversed(missing))
            checkpoint()
            log(f'Перевод: готово {completed}/{total} реплик, результат сохранён.')
        checkpoint()
    write_srt(manifest, manifest.data['scenes'])
    if all(s.get('ru_done') for s in selected):
        manifest.mark("translate", scenes=[s["id"] for s in selected])
    log("Перевод сохранён в translation_ru.srt (только для проверки).")


def scene_clip(manifest, scene, out_mp4, width, height):
    """Cut one scene from the normalised video, keeping its exact length and frame rate."""
    ff.cut_clip(manifest.data["video"], scene["start"], scene["end"], out_mp4, width, height)
    return out_mp4


WINDOW_SECONDS = 5.0


def windows_for(scene, fps=25.0, max_len=WINDOW_SECONDS):
    """Viggle and InfiniteTalk work on about 124 frames, so a long scene runs as equal windows that fit that budget."""
    max_len = min(max_len, 124.0 / max(1.0, fps) - 0.02)
    start, end = scene["start"], scene["end"]
    length = max(0.1, end - start)
    count = max(1, math.ceil(length / max_len - 1e-9))
    step = length / count
    return [{"start": round(start + i * step, 3), "end": round(start + (i + 1) * step, 3)} for i in range(count)]


def stage_swap_frames(manifest, session, scene_ids, log, steps=6):
    """Generate, for every window of every chosen scene, a frame where the main character is replaced."""
    frames = manifest.folder / "swap"
    frames.mkdir(exist_ok=True)
    scenes = [s for s in manifest.data["scenes"] if s["id"] in scene_ids and s.get("replace_image")]
    for i, scene in enumerate(scenes, 1):
        config = SWAP_MODELS[scene.get("swap_model", "viggle_image_swap")]
        windows = windows_for(scene, manifest.data["probe"]["fps"])
        previous = {(w['start'],w['end']):w for w in scene.get('windows',[])}
        windows = [previous.get((w['start'],w['end']),w) for w in windows]
        scene['windows'] = windows
        for j, window in enumerate(windows, 1):
            if window.get('swap_frame') and Path(window['swap_frame']).is_file():
                log(f'Кадр окна {j}/{len(windows)} уже готов, продолжаю.')
                continue
            log(f"Стадия 6а: кадр для сцены {scene['id']} окно {j}/{len(windows)} ({i}/{len(scenes)})…")
            at = (window["start"] + window["end"]) / 2
            source = ff.extract_frame(manifest.data["video"], at, frames / f"scene_{scene['id']:03d}_w{j:02d}_source.png")
            result = _run_wan2gp(session, {
                "model_type": config["model_type"],
                "prompt": SWAP_PROMPT,
                "image_mode": 1,
                "image_refs": [str(source), str(scene["replace_image"])],
                "video_prompt_type": "KI",
                "resolution": config["resolution"],
                "num_inference_steps": steps,
                **({"sample_solver": "viggle_v02", "guidance_scale": 1.0} if scene.get('swap_model')=='viggle_image_swap' else {"guidance_scale": 4.0}),
                "batch_size": 1,
            }, log, f"Замена кадра S{scene['id']} окно {j}")
            target = frames / f"scene_{scene['id']:03d}_w{j:02d}_swapped.png"
            take_file(session, _first_output(result), target)
            window["swap_frame"] = str(target)
            manifest.save()
        scene["windows"] = windows
        scene["swap_frame"] = windows[0]["swap_frame"] if windows else None
        manifest.save()
    log("Стадия 6а готова: кадры с заменой персонажей сохранены.")


def stage_viggle(manifest, session, scene_ids, resolution_label, log):
    """Transfer the motion of every window onto the frame where the character was replaced."""
    size = VIDEO_RESOLUTIONS[resolution_label]
    width, height = (int(v) for v in size.split("x"))
    clips = manifest.folder / "swapped"
    clips.mkdir(exist_ok=True)
    fps = manifest.data["probe"]["fps"]
    scenes = [s for s in manifest.data["scenes"] if s["id"] in scene_ids and s.get("windows")]
    for i, scene in enumerate(scenes, 1):
        parts = []
        windows = scene["windows"]
        if any((w["end"] - w["start"]) * fps > 124 for w in windows):
            windows = windows_for(scene, fps)
        for j, window in enumerate(windows, 1):
            log(f"Стадия 6б: сцена {scene['id']}, окно {j}/{len(windows)} ({i}/{len(scenes)})…")
            source = ff.cut_clip(manifest.data["video"], window["start"], window["end"],
                                 clips / f"scene_{scene['id']:03d}_w{j:02d}_source.mp4", width, height)
            result = _run_wan2gp(session, {
                "model_type": "viggle_animate",
                "prompt": "Prompt ignored. Don't write anything here.",
                "resolution": size,
                "video_length": _scene_frames(window, fps),
                "num_inference_steps": 3,
                "video_guide": str(source),
                "image_refs": [window["swap_frame"]],
                "video_prompt_type": "IVU",
                "sliding_window_size": 124,
                "sliding_window_overlap": 18,
            }, log, f"Viggle S{scene['id']} окно {j}")
            target = clips / f"scene_{scene['id']:03d}_w{j:02d}_swapped.mp4"
            take_file(session, _first_output(result), target)
            parts.append(target)
            window["swapped_clip"] = str(target)
            manifest.save()
        scene["swapped_clip"] = str(ff.concat_clips(parts, clips / f"scene_{scene['id']:03d}_swapped.mp4"))
        for key in ('dubbed_clip','fast_lipsync','lipsync_windows'):  # they show the previous picture
            scene.pop(key,None)
        manifest.save()
    log("Стадия 6б готова: сцены с заменёнными персонажами собраны.")


def available_voices(manifest):
    voices=dict(manifest.data.get('voices',{}))
    for scene in manifest.data['scenes']:
        if scene.get('voice_sample'):
            voices[f'MANUAL_S{scene["id"]:02d}']={'name':f'Загруженный образец S{scene["id"]:02d}','sample':scene['voice_sample']}
    for key,value in voices.items():
        value=dict(value)
        value['name']=manifest.data.get('voice_names',{}).get(key,value['name'])
        voices[key]=value
    return voices


def invalidate_dub(manifest,scene):
    for key in ('dub_audio','dubbed_clip','lipsync_windows','fast_lipsync'):
        scene.pop(key,None)
    manifest.data.pop('assembled',None)
    manifest.data['stages'].pop('assemble',None)


def find_line(manifest,key):
    scene_id,line_id=map(int,str(key).split(':'))
    scene=next(s for s in manifest.data['scenes'] if s['id']==scene_id)
    return scene,scene['segments'][line_id-1]


def assign_line_voice(manifest,line_key,voice_key):
    scene,segment=find_line(manifest,line_key)
    if voice_key and voice_key not in available_voices(manifest):raise ValueError('Выберите существующий голос.')
    segment['voice_override']=voice_key or ''
    invalidate_dub(manifest,scene)
    manifest.save()
    record('voice_override','saved',project=str(manifest.folder),line=line_key,voice=voice_key or 'original')


def voice_for_line(manifest,scene,segment):
    override=segment.get('voice_override')
    if override:
        voice=available_voices(manifest).get(override)
        if not voice:raise ValueError(f'Выбранный голос {override} недоступен. Переназначьте голос реплики.')
        sample=voice.get('sample') or segment.get('original_voice_sample')  # a person added by hand gets a sample before the dubbing
    else:sample=scene.get('voice_sample') or segment.get('original_voice_sample')
    if sample and not Path(sample).is_file():raise ValueError('Образец голоса недоступен. Повторите поиск голосов или загрузите образец.')
    return sample


@lru_cache(maxsize=128)
def _file_digest(path,size,mtime):
    digest=hashlib.sha256()
    with open(path,'rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def file_digest(path):
    path=Path(path).resolve()
    stat=path.stat()
    return _file_digest(str(path),stat.st_size,stat.st_mtime_ns)


def spoken_text(manifest,text):
    import re
    for original,replacement in manifest.data.get('pronunciation',{}).items():
        if original and replacement:
            text=re.sub(r'(?<!\w)'+re.escape(original)+r'(?!\w)',lambda _:replacement,text,flags=re.IGNORECASE)
    return text


def stage_original_voices(manifest,log,count=None,again=False):
    """count: how many voices there are; None lets the plugin find it out."""
    from .worker_runner import run
    if not again and count is None and manifest.done('original_voices') and manifest.data.get('voices') and all(Path(v['sample']).is_file() for v in manifest.data['voices'].values()):
        log('Оригинальные голоса уже сохранены.')
        return
    run('voice_worker.py',manifest.folder,log,extra=([str(count)] if count else ()))
    manifest.data=Manifest(manifest.folder).data


def stage_background(manifest,log):
    """Take the voices out of the original sound, so that music and noises stay in the film."""
    from . import soundtrack
    from .worker_runner import run
    if not manifest.data['probe'].get('has_audio',True) or soundtrack.background_ready(manifest):return
    run('background_worker.py',manifest.folder,log)
    manifest.data=Manifest(manifest.folder).data


def stage_fast_lipsync(manifest,scene_ids,log,face='main'):
    from .worker_runner import run
    run('fast_worker.py',manifest.folder,log,extra=['--face',face,'--scenes',','.join(map(str,scene_ids))])
    manifest.data=Manifest(manifest.folder).data


def speech_plan(manifest,scene,index,text):
    segment=scene['segments'][index]
    sample=voice_for_line(manifest,scene,segment)
    voice_hash=file_digest(sample) if sample else ''
    actual_text=spoken_text(manifest,text)
    duration=segment['end']-segment['start']
    next_start=scene['segments'][index+1]['start'] if index+1<len(scene['segments']) else scene['end']
    target=round(max(duration,min(duration+1.5,min(scene['end'],next_start-.04)-segment['start'])),3)
    revision=segment.get('tts_revision',0)
    def signature(values):return hashlib.sha256(json.dumps(values,ensure_ascii=False).encode()).hexdigest()
    raw_signature=signature([actual_text,voice_hash,'zonos3_mini-ru-v1',revision])
    return dict(sample=sample,text=actual_text,target=target,revision=revision,
                raw_signature=raw_signature,signature=signature([raw_signature,target,'natural-fit-v2']),
                legacy_signature=signature([actual_text,voice_hash,duration,'zonos3_mini-ru-v1']),
                key=f'{segment["start"]:.3f}:{segment["end"]:.3f}')


def pending_lines(manifest,scene_ids):
    """How many lines of each scene still have to be spoken by the model."""
    result={}
    for scene in manifest.data['scenes']:
        if scene['id'] not in scene_ids or not scene.get('ru'):continue
        cached,count=scene.get('speech_lines',{}),0
        for j,text in enumerate(scene['ru']):
            if not str(text).strip():continue
            try:plan=speech_plan(manifest,scene,j,text)
            except ValueError:  # its voice has to be found first
                count+=1
                continue
            entry=cached.get(plan['key'],{})
            raw=manifest.folder/'dub'/f'raw_{plan["raw_signature"][:20]}.wav'
            ready=(entry.get('signature')==plan['signature'] and Path(entry.get('fitted','missing')).is_file()) or raw.is_file() or (
                entry.get('raw_signature')==plan['raw_signature'] and Path(entry.get('raw','missing')).is_file())
            count+=not ready
        result[scene['id']]=count
    return result


def speech_settings(plan,rate='auto'):
    # The limit only guards against a runaway take: a tight one cuts the end of long Russian lines.
    return {
        "model_type": "zonos3_mini",
        "prompt": plan['text'],
        "audio_prompt_type": "A" if plan['sample'] else "",
        **({"audio_guide": str(plan['sample'])} if plan['sample'] else {}),
        "custom_settings": {"language": "ru", **({"speaking_rate": rate} if rate!='auto' else {})},
        "duration_seconds": round(max(15.0, 3 * plan['target'], len(plan['text'])/7),2),
        "num_inference_steps": 1,
    }


MAX_TEMPO = 1.3


def fast_take(raw):
    return Path(raw).with_name(Path(raw).stem+'_fast.wav')


def best_take(raw):
    """Shortest usable take of a line, with the length of its speech."""
    files=[path for path in (Path(raw),fast_take(raw)) if path.is_file()]
    takes=[take for take in ((ff.speech_length(path),path) for path in files) if take[0]>0]
    if not takes:takes=[take for take in ((ff.speech_length(path,0),path) for path in files) if take[0]>0]  # a whisper is better than a stopped film
    if not takes:raise RuntimeError('Синтезатор вернул тишину вместо речи. Повторите озвучку или измените текст реплики.')
    length,path=min(takes)
    return path,length


def retake_long_lines(session,scene,lines,dub,log):
    """A line much longer than its slot sounds rushed when only compressed: ask the model to speak faster. Silent takes are redone."""
    jobs={}
    for segment,plan,raw,fitted,j in lines:
        if fitted is not None or fast_take(raw).is_file():continue
        length=ff.speech_length(raw)
        ratio=length/plan['target']
        if length>0 and ratio<=MAX_TEMPO:continue
        rate='auto' if length<=0 else 'very_fast' if ratio>1.8 else 'fast'
        jobs[str(raw)]=(speech_settings(plan,rate),fast_take(raw),f"S{scene['id']} реплика {j + 1} (короче)")
    if not jobs:return
    log(f'Озвучка S{scene["id"]:02d}: {len(jobs)} реплик не помещаются по времени, записываю их быстрее…')
    try:synthesize(session,list(jobs.values()),log,lambda _:None)
    except TaskCancelled:raise
    except RuntimeError as exc:  # the first takes stay usable
        check_cancelled()
        log(f'Часть быстрых дублей не получилась ({exc}); использую первые варианты.')


def fill_missing_voices(manifest,scene_ids):
    """Give a line without a detected speaker the voice of its nearest neighbour, marked for review."""
    segments=[seg for scene in manifest.data['scenes'] for seg in scene.get('segments',[])]
    known=[seg for seg in segments if seg.get('original_voice_sample')]
    filled=0
    for scene in manifest.data['scenes']:
        if scene['id'] not in scene_ids or scene.get('voice_sample'):continue
        for seg in scene.get('segments',[]):
            if seg.get('original_voice_sample') or seg.get('voice_override') or not known:continue
            near=min(known,key=lambda k:max(k['start']-seg['end'],seg['start']-k['end'],0))
            seg.update(speaker=near.get('speaker'),original_voice_sample=near['original_voice_sample'],
                       voice_assignment_warning='Голос взят у соседней реплики: проверьте.')
            filled+=1
    if filled:manifest.save()
    return filled


def stage_voice(manifest, session, scene_ids, log,use_original=True):
    """Speak every translated line in the cloned voice of the scene's speaker and lay it on the scene timeline."""
    dub = manifest.folder / "dub"
    dub.mkdir(exist_ok=True)
    needs_original=any(not scene.get('voice_sample') and not seg.get('voice_override') and not seg.get('original_voice_sample')
                       for scene in manifest.data['scenes'] if scene['id'] in scene_ids for seg in scene.get('segments',[]))
    if use_original and needs_original:stage_original_voices(manifest,log)
    if use_original:
        fill_missing_voices(manifest,scene_ids)
        from .voice_worker import rebuild_samples
        rebuild_samples(manifest,log)
    scenes = [s for s in manifest.data['scenes'] if s['id'] in scene_ids and s.get('ru')]
    if not scenes:
        raise RuntimeError('Сначала переведите сцены или заполните перевод вручную.')
    for i, scene in enumerate(scenes, 1):
        log(f"Стадия 7а: озвучка сцены {scene['id']} ({i}/{len(scenes)})…")
        def ready(index,text):
            if not text.strip():return True
            plan=speech_plan(manifest,scene,index,text)
            entry=scene.get('speech_lines',{}).get(plan['key'],{})
            return entry.get('signature')==plan['signature'] and Path(entry.get('fitted','missing')).is_file()
        if all(ready(index,text) for index,text in enumerate(scene['ru'])) and Path(scene.get('dub_audio') or 'missing').is_file():
            scene['voice_cache_stats']=dict(generated=0,reused=sum(bool(text.strip()) for text in scene['ru']))
            manifest.save()
            log(f'Озвучка S{scene["id"]:02d}: все реплики уже готовы; дорожка и липсинк сохранены.')
            continue
        invalidate_dub(manifest,scene)
        items = []
        cached=scene.setdefault('speech_lines',{})
        lines=[]
        jobs={}
        generated_count=reused_count=refitted_count=0
        for j, (segment, text) in enumerate(zip(scene["segments"], scene["ru"])):
            if not text.strip():
                continue
            plan=speech_plan(manifest,scene,j,text)
            if use_original and not plan['sample']:
                raise RuntimeError(f'У S{scene["id"]:02d}, реплика {j+1}, не определён оригинальный голос. Выберите голос персонажа вручную.')
            entry=cached.get(plan['key'],{})
            if entry.get('signature')==plan['signature'] and Path(entry.get('fitted','missing')).is_file():
                reused_count+=1
                lines.append((segment,plan,None,Path(entry['fitted']),j))
                continue
            raw=dub/f'raw_{plan["raw_signature"][:20]}.wav'
            previous_raw=Path(entry.get('raw','missing'))
            reuse_raw=(entry.get('raw_signature')==plan['raw_signature'] or
                       (not plan['revision'] and entry.get('signature')==plan['legacy_signature'])) and previous_raw.is_file()
            if reuse_raw or raw.is_file():
                if reuse_raw:raw=previous_raw
                reused_count+=1
                refitted_count+=1
            else:
                if str(raw) not in jobs:generated_count+=1
                jobs[str(raw)]=(speech_settings(plan),raw,f"S{scene['id']} реплика {j + 1}")
            lines.append((segment,plan,raw,None,j))
        if reused_count:log(f'Озвучка S{scene["id"]:02d}: {reused_count} реплик уже готовы, использую сохранённые.')
        finished=[]
        def on_done(_):
            finished.append(1)
            log(f'Озвучка S{scene["id"]:02d}: готово {len(finished)}/{len(jobs)} новых реплик')
        if jobs:
            log(f'Озвучка S{scene["id"]:02d}: синтезирую 0/{len(jobs)} новых реплик…')
            synthesize(session,list(jobs.values()),log,on_done)
        retake_long_lines(session,scene,lines,dub,log)
        for segment,plan,raw,fitted,j in lines:
            if fitted is None:
                fitted = dub / f"speech_{plan['signature'][:20]}.wav"
                raw,length=best_take(raw)
                ff.fit_speech(raw,plan['target'],fitted)
                cached[plan['key']]=dict(signature=plan['signature'],raw_signature=plan['raw_signature'],raw=str(raw),fitted=str(fitted),
                                         spoken_text=plan['text'],target_seconds=plan['target'],tempo=round(max(1,length/plan['target']),2))
            items.append((fitted, segment["start"] - scene["start"]))
        manifest.save()
        scene_audio = dub / f"scene_{scene['id']:03d}.wav"
        ff.mix_lines(scene["end"] - scene["start"], items, scene_audio)
        scene["dub_audio"] = str(scene_audio)
        scene['voice_cache_stats']=dict(generated=generated_count,reused=reused_count)
        if refitted_count:scene['voice_cache_stats']['refitted']=refitted_count
        manifest.save()
    log("Стадия 7а готова: реплики озвучены.")


LIPSYNC_QUALITY = {
    "Быстро (12 шагов, 640×368)": (12, "360p (640×368)"),
    "Средне (18 шагов, 832×480)": (18, None),
    "Качество (27 шагов, 832×480)": (27, None),
}


def stage_lipsync(manifest, session, scene_ids, resolution_label, steps, log):
    """Re-time the mouth of every dubbed scene to its new Russian voice."""
    size = VIDEO_RESOLUTIONS[resolution_label]
    width, height = (int(v) for v in size.split("x"))
    if manifest.data['probe']['height'] > manifest.data['probe']['width']:
        width,height=height,width
        size=f'{width}x{height}'
    out_dir = manifest.folder / "lipsync"
    out_dir.mkdir(exist_ok=True)
    fps = 25.0
    scenes = [s for s in manifest.data["scenes"] if s["id"] in scene_ids and s.get("dub_audio")]
    for i, scene in enumerate(scenes, 1):
        windows = windows_for(scene,fps,max_len=3.2)
        previous = {(w['start'],w['end']):w for w in scene.get('lipsync_windows',[])}
        windows = [previous.get((w['start'],w['end']),w) for w in windows]
        scene['lipsync_windows'] = windows
        parts = []
        for j, window in enumerate(windows, 1):
            if window.get('dubbed_clip') and Path(window['dubbed_clip']).is_file():
                log(f'Липсинк S{scene["id"]}: окно {j}/{len(windows)} уже готово.')
                parts.append(Path(window['dubbed_clip']))
                continue
            log(f"Стадия 7б: сцена {scene['id']}, окно {j}/{len(windows)} ({i}/{len(scenes)})…")
            source = window.get("swapped_clip")
            if not source:
                base = scene.get('swapped_clip') or manifest.data['video']
                offset = scene['start'] if scene.get('swapped_clip') else 0
                source = ff.cut_clip(base, window["start"]-offset, window["end"]-offset,
                                     out_dir / f"scene_{scene['id']:03d}_w{j:02d}_source.mp4", width, height)
            first_frame = ff.extract_frame(source, 0.0, out_dir / f"scene_{scene['id']:03d}_w{j:02d}_first.png")
            speech = ff.cut_audio(scene["dub_audio"], window["start"] - scene["start"],
                                  window["end"] - window["start"], out_dir / f"scene_{scene['id']:03d}_w{j:02d}_speech.wav")
            speaking = any(seg['end']>window['start'] and seg['start']<window['end'] and text.strip()
                           for seg,text in zip(scene.get('segments',[]),scene.get('ru',[])))
            target = out_dir / f"scene_{scene['id']:03d}_w{j:02d}_dubbed.mp4"
            if not speaking:
                log(f'Липсинк S{scene["id"]} окно {j}: пауза в речи, сохраняю исходные кадры.')
                ff.fit_video_audio(source,speech,window['end']-window['start'],target,fps)
                parts.append(target)
                window['dubbed_clip']=str(target)
                manifest.save()
                continue
            result = _run_wan2gp(session, {
                "model_type": "infinitetalk",
                "prompt": "The person speaks naturally, lips moving in sync with the speech, keeping the original pose, framing and lighting.",
                "resolution": size,
                "video_length": max(17, min(81, 4*math.ceil((round((window['end']-window['start'])*fps)-1)/4)+1)),
                "force_fps": fps,
                "video_guide": str(source),
                "image_start": str(first_frame),
                "image_prompt_type": "S",
                "audio_guide": str(speech),
                "video_prompt_type": "GUV",
                "audio_prompt_type": "A",
                "denoising_strength": 0.9,
                "num_inference_steps": steps,
                "sliding_window_size": 81,
                "sliding_window_overlap": 17,
            }, log, f"Липсинк S{scene['id']} окно {j}")
            generated = take_file(session, _first_output(result), target.with_name(target.stem+'_raw'+Path(_first_output(result)).suffix))
            ff.fit_video_audio(generated,speech,window['end']-window['start'],target,fps)
            generated.unlink(missing_ok=True)
            parts.append(target)
            window["dubbed_clip"] = str(target)
            manifest.save()
        joined = ff.concat_clips(parts,out_dir/f"scene_{scene['id']:03d}_joined.mp4")
        scene['dubbed_clip'] = str(ff.fit_video_audio(joined,scene['dub_audio'],scene['end']-scene['start'],
                                  out_dir/f"scene_{scene['id']:03d}_dubbed.mp4",manifest.data['probe']['fps']))
        manifest.save()
    log("Стадия 7б готова: сцены с липсинком собраны.")


def publish_final(manifest, output):
    """Move a completed render to the main outputs directory, retaining project linkage."""
    OUTPUTS_DIR.mkdir(parents=True,exist_ok=True)
    name=f'TranslationStudio_{manifest.folder.name[:64]}_{time.strftime("%Y%m%d_%H%M%S")}_{uuid.uuid4().hex[:8]}.mp4'
    target=OUTPUTS_DIR/name
    shutil.move(str(output),str(target))
    manifest.data['assembled']=str(target)
    manifest.mark('assemble',path=str(target))
    record('final_export','complete',project=str(manifest.folder),output=str(target))
    return target


def film_parts(manifest, use_lipsync=True):
    """(start, end, changed picture or None) for the whole film; untouched neighbours are one piece."""
    parts, cursor = [], 0.0
    duration = manifest.data["probe"]["duration"]

    def add(start, end, clip=None):
        if parts and not clip and not parts[-1][2]:
            parts[-1] = (parts[-1][0], end, None)
        elif end - start > 0.001:
            parts.append((start, end, clip))
    for scene in manifest.data["scenes"]:
        clip = (scene.get("dubbed_clip") if use_lipsync else None) or scene.get("swapped_clip")
        if clip and Path(clip).is_file():
            add(cursor, scene["start"])
            add(scene["start"], scene["end"], str(clip))
            cursor = scene["end"]
    add(cursor, duration)
    return parts


def stage_assemble(manifest, log, use_lipsync=True):
    """Put the Russian lines into the original sound and save the film in the outputs folder."""
    from . import soundtrack
    parts = film_parts(manifest, use_lipsync)
    def stamp(path):
        info = Path(path).stat()
        return str(path), info.st_size, info.st_mtime_ns
    # Nothing changed since the last film: don't fill outputs with identical copies.
    contents = [soundtrack.VERSION, manifest.data.get('original_voice', 'sounds'), soundtrack.background_ready(manifest), [(a, b, clip and stamp(clip)) for a, b, clip in parts],
                [(a, b, stamp(path)) for a, b, path in soundtrack.film_lines(manifest)]]
    signature = hashlib.sha256(json.dumps(contents, default=str).encode()).hexdigest()
    ready = manifest.data.get('assembled')
    if ready and Path(ready).is_file() and manifest.data.get('assembled_signature') == signature:
        log(f"Готово, изменений не было: {ready}")
        return
    # The 480p working copy is only for analysis: the film keeps the resolution of the source.
    source = manifest.data.get('source')
    source = source if source and Path(source).is_file() else manifest.data["video"]
    duration = manifest.data["probe"]["duration"]
    output, sound = manifest.folder / 'final.mp4', manifest.folder / 'final.wav'
    try:
        synced = [(s['start'], s['end']) for s in manifest.data['scenes'] if use_lipsync and s.get('dubbed_clip') and Path(s['dubbed_clip']).is_file()]
        if not soundtrack.build(manifest, sound, log, synced):
            log('Голоса не удалось отделить от фона: исходный звук под репликами только приглушён.')
        check_cancelled()
        last = [0.]
        def progress(done):
            check_cancelled()
            if time.monotonic()-last[0] > .7:
                last[0] = time.monotonic()
                log(f'Сборка: {done:.1f}/{duration:.1f} с')
        ff.render_film(source, parts, sound, output, progress)
    finally:
        sound.unlink(missing_ok=True)
    manifest.data['assembled_signature'] = signature
    manifest.data['assembled_lipsync'] = bool(use_lipsync and any(s.get('dubbed_clip') for s in manifest.data['scenes']))
    output=publish_final(manifest,output)
    log(f"Готово: {output}")


def ffmpeg_tools_frame(manifest, scene, out_png):
    at = scene["start"] + min(0.5, max(0.0, (scene["end"] - scene["start"]) / 2))
    ff.extract_frame(manifest.data["video"], at, out_png)
    return out_png


def _scene_frames(scene, fps):
    frames = int(round((scene["end"] - scene["start"]) * fps))
    return max(17, min(124, frames))


CURRENT = {"job": None}
CANCEL = threading.Event()
WORK_LOCK = threading.Lock()


class TaskCancelled(RuntimeError):
    pass


def check_cancelled():
    if CANCEL.is_set():
        raise TaskCancelled("Задача остановлена. Завершённые сцены сохранены.")


def run_people_worker(folder, log):
    """Keep model loading/inference outside the UI and allow hard cancellation."""
    check_cancelled()
    worker = Path(__file__).with_name("people_worker.py")
    process = subprocess.Popen(
        [sys.executable, "-u", str(worker), str(folder)], cwd=str(WGP_ROOT),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    messages = []

    def read_output():
        for line in process.stdout:
            if line.startswith("SCENE_PROGRESS:"):
                messages.append(line[len("SCENE_PROGRESS:"):].strip())
    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    last_message = time.monotonic()
    try:
        while process.poll() is None:
            check_cancelled()
            while messages:
                log(messages.pop(0))
                last_message = time.monotonic()
            if time.monotonic() - last_message > 240:
                raise RuntimeError("Анализ не отвечал 4 минуты и остановлен. Можно повторить с сохранённой сцены.")
            time.sleep(0.2)
        reader.join(timeout=2)
        while messages:
            log(messages.pop(0))
        check_cancelled()
        if process.returncode:
            raise RuntimeError(f"Процесс анализа завершился с кодом {process.returncode}. См. сообщения выше.")
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        reader.join(timeout=2)
        process.stdout.close()


class _Progress:
    """Forward WanGP's own status messages and step percentages into the plugin log."""

    def __init__(self, log, label):
        def safe_log(message):
            try:
                log(message)
            except TaskCancelled:
                pass
        self.log = safe_log
        self.label = label
        self.last = -1

    def on_status(self, status):
        text = str(status or "").strip()
        if text:
            self.log(f"{self.label}: {text}")

    def on_progress(self, update):
        percent = int(getattr(update, "progress", 0) or 0)
        if percent >= self.last + 10 or percent >= 100:
            self.last = percent
            status = str(getattr(update, "status", "") or "").strip()
            self.log(f"{self.label}: {status or 'работа'} {percent}%")


def _describe(settings):
    keys = ("resolution", "num_inference_steps", "video_length", "duration_seconds", "denoising_strength", "model_type")
    return ", ".join(f"{k}={settings[k]}" for k in keys if settings.get(k) not in (None, "", 0))


def _run_wan2gp(session, settings, log=None, label="Генерация"):
    check_cancelled()
    if session is None:
        raise RuntimeError('Нет подключения к очереди WanGP. Перезапустите приложение.')
    record(label, 'submit', settings=settings)
    if log:
        log(f"{label}: запускаю модель {settings.get('model_type')} ({_describe(settings)}).")
    job = session.submit_task(settings, callbacks=_Progress(log, label) if log else None)
    CURRENT["job"] = job
    if CANCEL.is_set():
        _cancel_job(job)
    try:
        result = job.result()
    finally:
        CURRENT["job"] = None
    if log:
        log(f"{label}: готово.")
    record(label, 'result', success=result.success, files=getattr(result,'generated_files',[]), errors=getattr(result,'errors',[]))
    return result


def _cancel_job(job):
    """Remove the waiting tasks of this job first, then stop the running one. Other tasks in the queue are untouched."""
    try:
        core = getattr(job, '_session', None)
        mine = set(getattr(job, 'webui_client_ids', ()) or ())
        if core is not None and mine:
            waiting = [t['queue_id'] for t in core.list_queue()['tasks'] if t['client_id'] in mine and t['status'] == 'queued']
            for queue_id in reversed(waiting):
                try:
                    core.cancel_queue_task(queue_id)
                except KeyError:
                    pass
    except Exception as exc:
        record('cancel', 'queue_cleanup_failed', error=str(exc))
    job.cancel()


class _BatchProgress:
    """Collect every finished line as soon as WanGP reports it."""

    def __init__(self, on_file):
        self.on_file = on_file

    def on_output(self, payload):
        if isinstance(payload, dict) and payload.get('path'):
            self.on_file(str(payload.get('client_id', '')), payload['path'])


def synthesize(session, jobs, log, on_done, batch=12):
    """Speak many lines per queue submission. jobs: [(settings, target_wav, label)]; on_done runs once per saved line."""
    if session is None:
        raise RuntimeError('Нет подключения к очереди WanGP. Перезапустите приложение.')
    if not hasattr(session, 'submit_manifest'):
        for settings, target, label in jobs:
            take_file(session, _first_output(_run_wan2gp(session, settings, None, label)), target)
            on_done(target)
        return
    for start in range(0, len(jobs), batch):
        check_cancelled()
        chunk = jobs[start:start + batch]
        tag = uuid.uuid4().hex[:12]
        pending = {f'scene_studio_{tag}_{i}': target for i, (_, target, _) in enumerate(chunk)}
        lock = threading.Lock()

        def collect(client_id, path):
            with lock:
                target = pending.pop(client_id, None)
            if target is None:
                return
            try:
                take_file(session, path, target)
                on_done(target)
            except TaskCancelled:
                pass
            except OSError as exc:
                record('voice_batch', 'collect_failed', path=str(path), error=str(exc))

        settings = [dict(item, client_id=client_id) for client_id, (item, _, _) in zip(list(pending), chunk)]
        record('voice_batch', 'submit', lines=[label for _, _, label in chunk], prompts=[item['prompt'] for item in settings])
        job = session.submit_manifest(settings, callbacks=_BatchProgress(collect))
        CURRENT['job'] = job
        if CANCEL.is_set():
            _cancel_job(job)
        try:
            result = job.result()
        finally:
            CURRENT['job'] = None
        check_cancelled()
        errors = [str(e) for e in getattr(result, 'errors', None) or []]
        record('voice_batch', 'result', success=result.success, missing=len(pending), errors=errors)
        if pending:
            raise RuntimeError(errors[0] if errors else 'WanGP не вернул часть реплик. Повторите запуск: готовые реплики сохранены.')


def cancel_current():
    active = WORK_LOCK.locked()
    if active:
        CANCEL.set()
    job = CURRENT.get("job")
    done = getattr(job, "done", True)
    done = done() if callable(done) else done
    if job is not None and not done:
        _cancel_job(job)
        return True
    return active


def projects_summary():
    total = 0
    size = 0
    if PROJECTS_DIR.is_dir():
        for project in PROJECTS_DIR.iterdir():
            if project.is_dir():
                count, bytes_used = temp_summary(project)
                total += count
                size += bytes_used
    return total, size


def clean_all_projects():
    count, size = 0, 0
    if PROJECTS_DIR.is_dir():
        for project in PROJECTS_DIR.iterdir():
            if project.is_dir():
                freed_count, freed = clean_temp(project)
                count += freed_count
                size += freed
    return count, size


def _forget_in_gallery(session, path):
    """Drop an intermediate file from WanGP's gallery so that it doesn't show a missing file."""
    try:
        from shared.utils.gallery_sources import GALLERY_SOURCES
        gen = (getattr(session, '_session', None) or session)._state['gen']
        wanted = os.path.normcase(str(Path(path).resolve()))
        for source in GALLERY_SOURCES:
            files, settings = gen.get(source.files_key) or [], gen.get(source.settings_key) or []
            for index in reversed(range(len(files))):
                if isinstance(files[index], (str, os.PathLike)) and os.path.normcase(str(Path(files[index]).resolve())) == wanted:
                    del files[index]
                    if index < len(settings):
                        del settings[index]
    except Exception as exc:
        record('gallery_cleanup', 'skipped', error=str(exc))


# WanGP's own page selects the newest result and reads it for a moment: removing the file at once makes that page fail.
DISCARD_DELAY = 3.


def _discard(source):
    for leftover in (source, source.with_suffix('.json')):
        for _ in range(10):
            try:
                leftover.unlink(missing_ok=True)
                break
            except OSError:  # Windows: an antivirus or the player may still hold the file
                time.sleep(.2)
        else:
            record('intermediate_cleanup', 'failed', path=str(leftover))


def take_file(session, source, target):
    """WanGP always saves into outputs: move the intermediate result into the project instead of leaving a copy there."""
    source, target = Path(source).resolve(), Path(target).resolve()
    if source.is_relative_to(target.parent.parent):  # already a project file: never consume it
        shutil.copyfile(source, target)
        return target
    shutil.copyfile(source, target)
    _forget_in_gallery(session, source)
    if DISCARD_DELAY:
        threading.Timer(DISCARD_DELAY, _discard, (source,)).start()  # not a daemon: closing WanGP waits for it
    else:
        _discard(source)
    return target


def _first_output(result):
    if not getattr(result, "success", False):
        errors = getattr(result, "errors", None) or ["WanGP did not finish the task."]
        raise RuntimeError(str(errors[0]))
    files = getattr(result, "generated_files", None) or []
    if not files:
        raise RuntimeError("WanGP returned no output file.")
    return files[0]


def write_srt(manifest, scenes):
    lines, index = [], 1
    for scene in scenes:
        for seg, ru in zip(scene["segments"], scene.get("ru", [])):
            if not ru:
                continue
            lines += [str(index), f"{_ts(seg['start'])} --> {_ts(seg['end'])}", ru, ""]
            index += 1
    (manifest.folder / "translation_ru.srt").write_text("\n".join(lines), encoding="utf-8")


def translation_rows(manifest):
    return [[f"S{s['id']:02d}", i+1, _ts(seg['start']), _ts(seg['end']), seg['text'],
             (s.get('ru') or [])[i] if i < len(s.get('ru') or []) else '']
            for s in manifest.data['scenes'] for i, seg in enumerate(s.get('segments', []))]


def line_label(scene_id, index):
    return f'S{scene_id:02d}·{index}'


def line_key(label):
    scene_id, index = str(label).lstrip('S').split('·')
    return f'{int(scene_id)}:{int(index)}'


def line_note(scene, segment):
    notes = []
    entry = scene.get('speech_lines', {}).get(f'{segment["start"]:.3f}:{segment["end"]:.3f}', {})
    if entry.get('tempo', 1) > 1.5 and scene.get('dub_audio'):
        notes.append('Слишком длинно: сократите перевод')
    if segment.get('translation_warning'):
        notes.append(segment['translation_warning'])
    if segment.get('needs_review'):
        notes.append('Речь распознана неуверенно')
    if segment.get('voice_assignment_warning'):
        notes.append(segment['voice_assignment_warning'].rstrip('.'))
    return '; '.join(notes)


def line_voice(manifest, scene, segment, voices=None):
    voices = available_voices(manifest) if voices is None else voices
    key = segment.get('voice_override') or (f'MANUAL_S{scene["id"]:02d}' if scene.get('voice_sample') else segment.get('speaker'))
    return voices.get(key, {}).get('name', key or '—')


def editor_rows(manifest):
    """One table for everything about a line: time, voice, original, translation and what to check."""
    voices = available_voices(manifest)
    rows = []
    for scene in manifest.data['scenes']:
        texts = scene.get('ru') or []
        for i, seg in enumerate(scene.get('segments', [])):
            minutes, seconds = divmod(seg['start'], 60)
            rows.append([line_label(scene['id'], i+1), f"{int(minutes):02d}:{seconds:04.1f} · {seg['end']-seg['start']:.1f} с",
                         line_voice(manifest, scene, seg, voices), seg['text'], texts[i] if i < len(texts) else '', line_note(scene, seg)])
    return rows


def save_editor_rows(manifest, rows):
    current = translation_rows(manifest)
    edited = {str(row[0]): row for row in rows}
    labels = [line_label(int(row[0][1:]), row[1]) for row in current]
    if len(rows) != len(current) or set(edited) != set(labels) or any(str(edited[l][3] or '') != row[4] for l, row in zip(labels, current)):
        raise ValueError('Таблица относится к другому варианту распознавания. Выберите видео или проект заново.')
    full = [[*row[:5], edited[label][4]] for label, row in zip(labels, current)]
    return save_translation(manifest, full, translation_revision(manifest))


def translation_revision(manifest):
    return hashlib.sha256(json.dumps(translation_rows(manifest), ensure_ascii=False).encode()).hexdigest()


def save_translation(manifest, rows, revision):
    if translation_revision(manifest) != revision:
        raise ValueError('Перевод изменился. Нажмите «Обновить перевод» перед редактированием.')
    current = translation_rows(manifest)
    if len(rows) != len(current) or any(list(row[:5]) != old[:5] for row, old in zip(rows, current)):
        raise ValueError('Редактируйте только последний столбец «Русский перевод». Номера и оригинал менять нельзя.')
    changed = set()
    lookup = {(row[0], int(row[1])): str(row[5] or '').strip() for row in rows}
    for scene in manifest.data['scenes']:
        new = [lookup[(f"S{scene['id']:02d}", i+1)] for i in range(len(scene.get('segments', [])))]
        if new == (scene.get('ru') or ['']*len(new)):
            continue
        changed.add(scene['id'])
        for segment, before, after in zip(scene['segments'], (scene.get('ru') or []) + ['']*len(new), new):
            if after and after != before:  # the user has settled this line
                segment.pop('translation_warning', None)
        scene['ru'] = new
        scene['ru_done'] = bool(new) and all(new)
        for key in ('dub_audio','dubbed_clip'):
            scene.pop(key, None)
        scene.pop('lipsync_windows',None)
        for window in scene.get('windows', []):
            window.pop('dubbed_clip', None)
    if changed:
        manifest.data.pop('assembled', None)
        manifest.data['stages'].pop('assemble', None)
        manifest.data['stages'].pop('translate', None)
        manifest.save()
        write_srt(manifest, manifest.data['scenes'])
    record('translation_edit','saved',project=str(manifest.folder),scenes=sorted(changed))
    return len(changed)


def _ts(seconds):
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
