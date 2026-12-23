import json
import math
import os
import re
import subprocess
from pathlib import Path

WGP_ROOT = Path(__file__).resolve().parents[3]
FFMPEG_DIR = WGP_ROOT / "ffmpeg_bins"
FFMPEG = str(FFMPEG_DIR / "ffmpeg.exe")
FFPROBE = str(FFMPEG_DIR / "ffprobe.exe")
if FFMPEG_DIR.is_dir() and str(FFMPEG_DIR) not in os.environ.get("PATH", ""):
    os.environ["PATH"] = str(FFMPEG_DIR) + os.pathsep + os.environ.get("PATH", "")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _run(args):
    proc = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg failed: " + proc.stderr.strip()[-600:])
    return proc


def probe(path):
    proc = _run([FFPROBE, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)])
    data = json.loads(proc.stdout)
    video = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
    if video is None:
        raise RuntimeError("The file has no video stream.")
    num, den = (video.get("avg_frame_rate") or "25/1").split("/")
    fps = float(num) / float(den) if float(den) else 25.0
    return {
        "duration": float(data["format"].get("duration", 0.0)),
        "width": int(video["width"]),
        "height": int(video["height"]),
        "fps": round(fps, 3),
        "has_audio": any(s["codec_type"] == "audio" for s in data["streams"]),
    }


def normalize(src, out_video, out_audio, max_height=480, has_audio=True, duration=0.0):
    scale = f"scale=-2:'min({max_height},ih)'"
    _run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-map", "0:v:0", "-map", "0:a:0?",
          "-vf", scale, "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
          "-c:a", "aac", "-b:a", "160k", str(out_video)])
    if has_audio:
        _run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-i", str(out_video), "-vn", "-ac", "1", "-ar", "16000",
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
          "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", str(out_mp4)])
    return out_mp4


def assemble(video, parts, out_mp4):
    """parts: ("original", start, end) for the untouched film, ("clip", path) for a generated scene.

    Every part is re-encoded to the same size and frame rate so that the concatenation is seamless.
    """
    import tempfile
    listing = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        info = probe(video)
        size = f"{info['width']}x{info['height']}"
        for index, part in enumerate(parts):
            path = tmp_dir / f"{index:04d}.mp4"
            crop = f"crop={info['width']}:{info['height']}"
            common = ["-vf", f"scale={size}:force_original_aspect_ratio=increase,{crop},setsar=1",
                      "-r", str(info["fps"]), "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"]
            if part[0] == "original":
                _, start, end = part
                _run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
                      "-i", str(video), *common, str(path)])
            else:
                _run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-i", str(part[1]), *common, str(path)])
            listing.append(path)
        joined = tmp_dir / "joined.mp4"
        _concat(listing, tmp_dir / "parts.txt", joined)
        if info["has_audio"]:
            _run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-i", str(joined), "-i", str(video),
                  "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "copy", "-shortest", str(out_mp4)])
        else:
            joined.replace(out_mp4)


def _concat(paths, list_file, out_mp4):
    list_file.write_text("".join(f"file '{p.as_posix()}'\n" for p in paths), encoding="utf-8")
    _run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(list_file),
          "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", str(out_mp4)])


def audio_duration(path):
    proc = _run([FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)])
    return float(proc.stdout.strip() or 0.0)


def atempo_to_fit(src, target_seconds, out_wav):
    """Speed a voice line up or down, without changing its pitch, so that it fills the original line."""
    length = audio_duration(src)
    if length <= 0 or target_seconds <= 0:
        _run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-c:a", "pcm_s16le", str(out_wav)])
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


def mix_lines(duration, items, out_wav, rate=24000):
    """items: [(wav_path, start_seconds)] placed on a silent track of the given duration."""
    length = f"{max(0.1, duration):.3f}"
    if not items:
        _run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-t", length,
              "-i", f"anullsrc=r={rate}:cl=mono", "-c:a", "pcm_s16le", str(out_wav)])
        return out_wav
    args = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-t", length, "-i",
            f"anullsrc=r={rate}:cl=mono"]
    for path, _ in items:
        args += ["-i", str(path)]
    filters, labels = [], ["[0:a]"]
    for index, (_, start) in enumerate(items, start=1):
        delay = int(max(0, start) * 1000)
        filters.append(f"[{index}:a]aresample={rate},adelay={delay}|{delay}[a{index}]")
        labels.append(f"[a{index}]")
    filters.append("".join(labels) + f"amix=inputs={len(labels)}:duration=first:normalize=0[out]")
    args += ["-filter_complex", ";".join(filters), "-map", "[out]", "-c:a", "pcm_s16le", str(out_wav)]
    _run(args)
    return out_wav


def extract_frame(video, at, out_png):
    _run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{max(0.0, at):.3f}", "-i", str(video),
          "-frames:v", "1", str(out_png)])
    return out_png
