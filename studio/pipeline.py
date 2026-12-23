import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path

from . import ffmpeg_tools as ff
from .ffmpeg_tools import WGP_ROOT

PROJECTS_DIR = WGP_ROOT / "outputs" / "scene_studio"
TEMP_FOLDERS = ("frames",)
TEMP_SUFFIXES = (".tmp",)
VIDEO_RESOLUTIONS = {"480p (832×480)": "832x480", "360p (640×368)": "640x368"}
SWAP_MODELS = {
    "viggle_image_swap": {"model_type": "qwen_image_21_viggle_image_swap_7B", "resolution": "1328x752"},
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


def project_dir_for(source):
    source = Path(source)
    stat = source.stat()
    key = f"{source.resolve()}|{stat.st_size}|{int(stat.st_mtime)}"
    tag = hashlib.sha1(key.encode("utf-8")).hexdigest()[:8]
    folder = PROJECTS_DIR / f"{source.stem}_{tag}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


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
    if manifest.done("normalize"):
        log("Стадия 1 уже выполнена, пропускаю.")
        return
    video = manifest.folder / "01_video_480p.mp4"
    audio = manifest.folder / "01_audio_16k.wav"
    log("Стадия 1: нормализация видео и извлечение аудио…")
    info = ff.probe(source)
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
    total = len(manifest.data["scenes"])
    for i, scene in enumerate(manifest.data["scenes"], 1):
        log(f"Стадия 3б: персонажи, сцена {i}/{total}…")
        middle = (scene["start"] + scene["end"]) / 2
        png = ff.extract_frame(manifest.data["video"], middle, frames / f"scene_{scene['id']:03d}.png")
        with Image.open(png) as image:
            people = vision.describe_people(image.convert("RGB"))
        scene.update(people=people.get("people"), characters=people.get("characters", []))
        manifest.save()
    manifest.mark("people", scenes=total)
    log("Стадия 3б готова: персонажи по сценам.")


def stage_translate(manifest, vision, scene_ids, log):
    selected = [s for s in manifest.data["scenes"] if s["id"] in scene_ids and s.get("segments")]
    if not selected:
        raise RuntimeError("Нет выбранных сцен с распознанной речью. Сначала запустите анализ.")
    for n, scene in enumerate(selected, 1):
        log(f"Стадия 5: перевод сцены {scene['id']} ({n}/{len(selected)})…")
        if scene.get("ru_done"):
            continue
        texts = [s["text"] for s in scene["segments"]]
        scene["ru"] = vision.translate_lines(texts)
        scene["ru_done"] = True
        manifest.save()
    write_srt(manifest, selected)
    manifest.mark("translate", scenes=[s["id"] for s in selected])
    log("Стадия 5 готова: русский перевод сохранён в translation_ru.srt (только для проверки).")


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
        for j, window in enumerate(windows, 1):
            log(f"Стадия 6а: кадр для сцены {scene['id']} окно {j}/{len(windows)} ({i}/{len(scenes)})…")
            at = (window["start"] + window["end"]) / 2
            source = ff.extract_frame(manifest.data["video"], at, frames / f"scene_{scene['id']:03d}_w{j:02d}_source.png")
            result = _run_wan2gp(session, {
                "model_type": config["model_type"],
                "prompt": SWAP_PROMPT,
                "image_mode": 1,
                "image_start": str(source),
                "image_refs": [str(scene["replace_image"])],
                "video_prompt_type": "KI",
                "resolution": config["resolution"],
                "num_inference_steps": steps,
                "sample_solver": "viggle_v02",
                "guidance_scale": 1.0,
                "batch_size": 1,
            }, log, f"Замена кадра S{scene['id']} окно {j}")
            target = frames / f"scene_{scene['id']:03d}_w{j:02d}_swapped.png"
            shutil.copyfile(_first_output(result), target)
            window["swap_frame"] = str(target)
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
            shutil.copyfile(_first_output(result), target)
            parts.append(target)
            window["swapped_clip"] = str(target)
            manifest.save()
        scene["swapped_clip"] = str(ff.concat_clips(parts, clips / f"scene_{scene['id']:03d}_swapped.mp4"))
        manifest.save()
    log("Стадия 6б готова: сцены с заменёнными персонажами собраны.")


def stage_voice(manifest, session, scene_ids, log):
    """Speak every translated line in the cloned voice of the scene's speaker and lay it on the scene timeline."""
    dub = manifest.folder / "dub"
    dub.mkdir(exist_ok=True)
    scenes = [s for s in manifest.data["scenes"] if s["id"] in scene_ids and s.get("ru") and s.get("voice_sample")]
    for i, scene in enumerate(scenes, 1):
        log(f"Стадия 7а: озвучка сцены {scene['id']} ({i}/{len(scenes)})…")
        items = []
        for j, (segment, text) in enumerate(zip(scene["segments"], scene["ru"])):
            if not text.strip():
                continue
            result = _run_wan2gp(session, {
                "model_type": "zonos3_mini",
                "prompt": text,
                "audio_prompt_type": "A",
                "audio_guide": str(scene["voice_sample"]),
                "duration_seconds": max(1.0, segment["end"] - segment["start"]),
                "num_inference_steps": 1,
            }, log, f"Озвучка S{scene['id']} реплика {j + 1}")
            raw = dub / f"scene_{scene['id']:03d}_line_{j:03d}.wav"
            shutil.copyfile(_first_output(result), raw)
            fitted = dub / f"scene_{scene['id']:03d}_line_{j:03d}_fit.wav"
            ff.atempo_to_fit(raw, segment["end"] - segment["start"], fitted)
            items.append((fitted, segment["start"] - scene["start"]))
        scene_audio = dub / f"scene_{scene['id']:03d}.wav"
        ff.mix_lines(scene["end"] - scene["start"], items, scene_audio)
        scene["dub_audio"] = str(scene_audio)
        manifest.save()
    log("Стадия 7а готова: голосовые дорожки сцен собраны.")


LIPSYNC_QUALITY = {
    "Быстро (12 шагов, 640×368)": (12, "360p (640×368)"),
    "Средне (18 шагов, 832×480)": (18, None),
    "Качество (27 шагов, 832×480)": (27, None),
}


def stage_lipsync(manifest, session, scene_ids, resolution_label, steps, log):
    """Re-time the mouth of every dubbed scene to its new Russian voice."""
    size = VIDEO_RESOLUTIONS[resolution_label]
    width, height = (int(v) for v in size.split("x"))
    out_dir = manifest.folder / "lipsync"
    out_dir.mkdir(exist_ok=True)
    fps = manifest.data["probe"]["fps"]
    scenes = [s for s in manifest.data["scenes"] if s["id"] in scene_ids and s.get("dub_audio")]
    for i, scene in enumerate(scenes, 1):
        windows = scene.get("windows") or []
        if not windows or any((w["end"] - w["start"]) * fps > 124 for w in windows):
            windows = windows_for(scene, fps)
        parts = []
        for j, window in enumerate(windows, 1):
            log(f"Стадия 7б: сцена {scene['id']}, окно {j}/{len(windows)} ({i}/{len(scenes)})…")
            source = window.get("swapped_clip")
            if not source:
                source = ff.cut_clip(manifest.data["video"], window["start"], window["end"],
                                     out_dir / f"scene_{scene['id']:03d}_w{j:02d}_source.mp4", width, height)
            first_frame = ff.extract_frame(source, 0.0, out_dir / f"scene_{scene['id']:03d}_w{j:02d}_first.png")
            speech = ff.cut_audio(scene["dub_audio"], window["start"] - scene["start"],
                                  window["end"] - window["start"], out_dir / f"scene_{scene['id']:03d}_w{j:02d}_speech.wav")
            result = _run_wan2gp(session, {
                "model_type": "infinitetalk",
                "prompt": "The person speaks naturally, lips moving in sync with the speech, keeping the original pose, framing and lighting.",
                "resolution": size,
                "video_length": _scene_frames(window, fps),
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
            target = out_dir / f"scene_{scene['id']:03d}_w{j:02d}_dubbed.mp4"
            shutil.copyfile(_first_output(result), target)
            parts.append(target)
            window["dubbed_clip"] = str(target)
            manifest.save()
        scene["dubbed_clip"] = str(ff.concat_clips(parts, out_dir / f"scene_{scene['id']:03d}_dubbed.mp4"))
        manifest.save()
    log("Стадия 7б готова: сцены с липсинком собраны.")


def stage_assemble(manifest, log):
    """Join the replaced scenes with the untouched parts of the film and save it in the outputs folder."""
    clips = []
    cursor = 0.0
    duration = manifest.data["probe"]["duration"]
    for scene in manifest.data["scenes"]:
        if scene["start"] > cursor + 0.01:
            clips.append(("original", cursor, scene["start"]))
        generated = scene.get("dubbed_clip") or scene.get("swapped_clip")
        clips.append(("clip", generated) if generated else ("original", scene["start"], scene["end"]))
        cursor = scene["end"]
    if cursor < duration - 0.01:
        clips.append(("original", cursor, duration))
    output = WGP_ROOT / "outputs" / f"{Path(manifest.data['source']).stem}_replaced.mp4"
    ff.assemble(manifest.data["video"], clips, output)
    manifest.data["assembled"] = str(output)
    manifest.mark("assemble", path=str(output))
    log(f"Готово: {output}")


def ffmpeg_tools_frame(manifest, scene, out_png):
    at = scene["start"] + min(0.5, max(0.0, (scene["end"] - scene["start"]) / 2))
    ff.extract_frame(manifest.data["video"], at, out_png)
    return out_png


def _scene_frames(scene, fps):
    frames = int(round((scene["end"] - scene["start"]) * fps))
    return max(17, min(124, frames))


CURRENT = {"job": None}


class _Progress:
    """Forward WanGP's own status messages and step percentages into the plugin log."""

    def __init__(self, log, label):
        self.log = log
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
    if log:
        log(f"{label}: запускаю модель {settings.get('model_type')} ({_describe(settings)}).")
    job = session.submit_task(settings, callbacks=_Progress(log, label) if log else None)
    CURRENT["job"] = job
    try:
        result = job.result()
    finally:
        CURRENT["job"] = None
    if log:
        log(f"{label}: готово.")
    return result


def cancel_current():
    job = CURRENT.get("job")
    if job is not None and not getattr(job, "done", True):
        job.cancel()
        return True
    return False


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


def _ts(seconds):
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
