"""Disposable GPU worker: terminating it releases Qwen and its CUDA context."""
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def log(message):
    print("SCENE_PROGRESS:" + str(message).replace("\n", " "), flush=True)


def main():
    from plugins.scene_studio.studio import pipeline
    from plugins.scene_studio.studio.models import VisionLanguage
    manifest = pipeline.Manifest(Path(sys.argv[1]))
    log("Загружаю Qwen для анализа кадров; первый запуск может занять несколько минут…")
    vision = VisionLanguage()
    try:
        log("Модель загружена. Начинаю анализ персонажей.")
        pipeline.stage_people(manifest, vision, log)
    finally:
        vision.unload()
    log("Персонажи: анализ завершён, видеопамять освобождена.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        main()
    except Exception as exc:
        log(f"Ошибка анализа: {exc}")
        traceback.print_exc()
        sys.exit(1)
