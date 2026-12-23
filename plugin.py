# Scene Studio: scene splitting, per-scene analysis, subtitles, character replacement, dubbing and lip-sync.

import os
import threading
import time
import traceback

import gradio as gr

from shared.utils.plugins import WAN2GPPlugin
from shared.utils.process_locks import acquire_GPU_ressources, any_GPU_process_running, release_GPU_ressources
from shared.utils.generation_state import set_generation_state

from .studio import pipeline
from .studio.models import Transcriber, VisionLanguage

PlugIn_Name = "Scene Studio"
PlugIn_Id = "SceneStudio"
TABLE_HEADERS = ["Сцена", "Начало", "Конец", "Длит., с", "Язык", "Людей", "Персонажи", "Перевод", "Замена", "Голос", "Озвучка"]
WHISPER_MODELS = ["medium", "large-v3", "base"]
MODELS_NOTE = """**Какие модели работают**
- Речь: Whisper (выберите размер слева).
- Персонажи и перевод: Qwen2.5-VL-7B-Instruct, один кадр на сцену.
- Первый кадр с новым персонажем: Qwen Image 2.1 Viggle Swap 7B (6 шагов) или MiniMax H3-Image 20B.
- Перенос движения: Viggle Animate 20B, **всегда 3 шага**, окна до 124 кадров.
- Голос: Zonos3 Mini, клонирование по вашему mp3, 1 шаг.
- Липсинк: InfiniteTalk 14B, шаги и разрешение задаются слева."""
PREVIEW_STYLE = """<style>
#scene-studio-preview { display: flex; align-items: center; justify-content: center; height: 220px; width: 420px; max-width: 100%; min-height: 140px; min-width: 240px; resize: both; overflow: hidden; }
#scene-studio-preview > .block, #scene-studio-preview .block { width: 100%; height: 100%; margin: 0; display: flex; align-items: center; justify-content: center; }
#scene-studio-preview video { max-width: 100%; max-height: 100%; width: auto; height: auto; object-fit: contain; margin: auto; }
.scene-studio-char { max-width: 260px; }
.scene-studio-char .image-container, .scene-studio-char .upload-container { height: 200px !important; }
.scene-studio-char img { max-height: 180px; width: auto; object-fit: contain; margin: auto; }
.scene-studio-voice { max-width: 320px; }
.scene-studio-voice .upload-container, .scene-studio-voice .audio-container { height: 170px !important; }
</style>"""
SWAP_MODEL_LABELS = {
    "Qwen Image 2.1 Viggle Image Swap 7B (быстрее)": "viggle_image_swap",
    "MiniMax H3-Image Pruned 20B": "minimax_h3_image",
}


def fmt_time(seconds):
    minutes, sec = divmod(float(seconds), 60)
    return f"{int(minutes):02d}:{sec:05.2f}"


def scene_rows(manifest):
    rows = []
    for scene in manifest.data.get("scenes", []):
        appearances = "; ".join(c.get("appearance", "") for c in scene.get("characters", []) if c.get("appearance"))
        rows.append([
            f"S{scene['id']:02d}", fmt_time(scene["start"]), fmt_time(scene["end"]), scene["length"],
            scene.get("language", "—"), scene.get("people", "—") if scene.get("people") is not None else "—",
            appearances or "—", "да" if scene.get("ru_done") else "—", "да" if scene.get("swap_frame") else "—",
            "да" if scene.get("voice_sample") else "—", "да" if scene.get("dub_audio") else "—",
        ])
    return rows


def scene_choices(manifest):
    return [f"S{scene['id']:02d}" for scene in manifest.data.get("scenes", [])]


def parse_choices(values):
    return [int(v[1:]) for v in (values or []) if v.startswith("S")]


def cleanup_label(folder):
    count, size = pipeline.temp_summary(folder)
    return gr.update(value=f"Очистить временные файлы: {count} ({size / 1048576:.1f} МБ)")


class SceneStudioPlugin(WAN2GPPlugin):
    def setup_ui(self):
        self.request_component("state")
        self.api_session = None
        self.add_tab(tab_id=PlugIn_Id, label=PlugIn_Name, component_constructor=self.create_ui)

    def create_ui(self, api_session=None):
        self.api_session = api_session
        state = self.state
        with gr.Row():
            with gr.Column(scale=3):
                gr.Markdown(
                    "**Scene Studio** — сцены, персонажи, перевод, замена, озвучка и липсинк. "
                    "Проект хранится в `outputs/scene_studio/<видео>/`, итоговое видео — в `outputs/`."
                )
                gr.HTML(PREVIEW_STYLE, padding=False)
                with gr.Column(elem_id="scene-studio-preview"):
                    video = gr.Video(label="Видео", sources=["upload"])
                with gr.Accordion("Настройки", open=True):
                    with gr.Row():
                        whisper_model = gr.Dropdown(choices=WHISPER_MODELS, value="medium", label="Whisper (распознавание речи)")
                        threshold = gr.Slider(0.1, 0.8, value=0.35, step=0.05, label="Порог смены сцены")
                    with gr.Row():
                        resolution = gr.Dropdown(choices=list(pipeline.VIDEO_RESOLUTIONS), value=list(pipeline.VIDEO_RESOLUTIONS)[0],
                                                 label="Разрешение замены и липсинка")
                        swap_model = gr.Dropdown(choices=list(SWAP_MODEL_LABELS), value=list(SWAP_MODEL_LABELS)[0],
                                                 label="Модель первого кадра")
                    with gr.Row():
                        swap_steps = gr.Slider(4, 12, value=6, step=1, label="Шаги первого кадра")
                        lipsync_steps = gr.Slider(8, 27, value=12, step=1, label="Шаги липсинка")
                    gr.Markdown(MODELS_NOTE)
                with gr.Row():
                    character = gr.Image(label="Картинка персонажа", type="filepath", sources=["upload"],
                                         height=200, elem_classes="scene-studio-char")
                    voice = gr.Audio(label="Голос персонажа (mp3 и другие форматы)", type="filepath", sources=["upload"],
                                     elem_classes="scene-studio-voice")
                project = gr.Textbox(label="Папка проекта", interactive=False)
                status = gr.Textbox(label="Журнал", lines=16, max_lines=40, autoscroll=True, interactive=False,
                                    value="Загрузите видео и нажмите «1–2. Распознать речь и разбить на сцены».")
            with gr.Column(scale=1, min_width=260):
                gr.Markdown("### Действия")
                split_btn = gr.Button("1–2. Распознать речь и разбить на сцены", variant="primary")
                analyze_btn = gr.Button("3. Персонажи по сценам")
                translate_btn = gr.Button("5. Перевести выбранные сцены")
                assign_btn = gr.Button("Назначить замену выбранным сценам")
                frames_btn = gr.Button("6а. Новые кадры персонажей")
                viggle_btn = gr.Button("6б. Перенос движения")
                voice_assign_btn = gr.Button("Назначить голос выбранным сценам")
                voice_btn = gr.Button("7а. Озвучить сцены")
                lipsync_btn = gr.Button("7б. Липсинк сцен")
                assemble_btn = gr.Button("8. Собрать итоговое видео", variant="primary")
                gr.Markdown("---")
                cancel_btn = gr.Button("Отменить текущую задачу")
                reset_gpu_btn = gr.Button("Сбросить блокировку GPU")
                cleanup_btn = gr.Button("Очистить временные файлы: 0 (0.0 МБ)")
                clean_all_btn = gr.Button("Очистить все проекты")
        with gr.Row():
            table = gr.Dataframe(headers=TABLE_HEADERS, datatype=["str"] * 11, interactive=False, label="Сцены")
        selected = gr.CheckboxGroup(choices=[], value=[], label="Сцены: перевод, замена, голос")

        outputs = [table, selected, status, project, cleanup_btn]
        split_btn.click(fn=self.run_split, inputs=[video, threshold, whisper_model, state], outputs=outputs)
        analyze_btn.click(fn=self.run_analyze, inputs=[video, state], outputs=outputs)
        translate_btn.click(fn=self.run_translate, inputs=[video, selected, state], outputs=outputs)
        assign_btn.click(fn=self.run_assign, inputs=[video, selected, character, swap_model], outputs=[status, table])
        frames_btn.click(fn=self.run_frames, inputs=[video, selected, swap_steps, state], outputs=outputs)
        viggle_btn.click(fn=self.run_viggle, inputs=[video, selected, resolution, state], outputs=outputs)
        voice_assign_btn.click(fn=self.run_assign_voice, inputs=[video, selected, voice], outputs=[status, table])
        voice_btn.click(fn=self.run_voice, inputs=[video, selected, state], outputs=outputs)
        lipsync_btn.click(fn=self.run_lipsync, inputs=[video, selected, resolution, lipsync_steps, state], outputs=outputs)
        assemble_btn.click(fn=self.run_assemble, inputs=[video], outputs=[status, cleanup_btn])
        cancel_btn.click(fn=self.run_cancel, outputs=[status])
        reset_gpu_btn.click(fn=self.run_reset_gpu, inputs=[state], outputs=[status])
        cleanup_btn.click(fn=self.run_cleanup, inputs=[video], outputs=[status, cleanup_btn])
        clean_all_btn.click(fn=self.run_clean_all, outputs=[status, cleanup_btn])

    @staticmethod
    def _gpu_busy_with_other_work(threshold_mb=2500):
        """True when the GPU really holds a generation: Windows lists every graphics app as a compute app, so judge by memory."""
        try:
            import subprocess
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=15).stdout
            used = [int(line.strip()) for line in out.splitlines() if line.strip().isdigit()]
            return bool(used) and max(used) > threshold_mb
        except Exception:
            return False

    @staticmethod
    def _clear_gpu_status(state):
        gen = state.get("gen") if isinstance(state, dict) else None
        if isinstance(gen, dict):
            gen.pop("process_hierarchy", None)
            gen.pop("main_process_running", None)
            set_generation_state(gen, process_status=None)

    def _acquire_gpu(self, state):
        if any_GPU_process_running(state, PlugIn_Id):
            if not self._gpu_busy_with_other_work():
                self._clear_gpu_status(state)
            else:
                raise gr.Error("Видеокарта занята другой задачей. Дождитесь её завершения или нажмите «Сбросить блокировку GPU».")
        acquire_GPU_ressources(state, PlugIn_Id, PlugIn_Name, gr=gr)

    def _release_gpu(self, state):
        release_GPU_ressources(state, PlugIn_Id)

    def _run_threaded(self, work):
        logs, error = [], []

        def log(message):
            logs.append(str(message))

        def target():
            try:
                work(log)
            except Exception as exc:
                traceback.print_exc()
                error.append(str(exc))

        thread = threading.Thread(target=target, daemon=True)
        thread.start()
        while thread.is_alive():
            yield "\n".join(logs[-200:]) + "\n\n*работает…*"
            time.sleep(0.5)
        thread.join()
        text = "\n".join(logs[-400:])
        yield f"ОШИБКА: {error[0]}\n\n{text}" if error else text

    def _finish(self, folder, message="Готово."):
        manifest = pipeline.Manifest(folder)
        pipeline.clean_temp(folder)
        scenes = manifest.data.get("scenes", [])
        speech = sum(len(s.get("segments", [])) for s in scenes)
        text = message if speech else f"{message} Речь не найдена: сцены готовы, можно работать с персонажами."
        return (scene_rows(manifest),
                gr.update(choices=scene_choices(manifest), value=scene_choices(manifest)),
                text, str(folder), cleanup_label(folder))

    def run_split(self, video, threshold, whisper_model, state):
        if not video:
            raise gr.Error("Сначала загрузите видео.")
        folder = pipeline.project_dir_for(video)
        manifest = pipeline.Manifest(folder)
        self._acquire_gpu(state)

        def work(log):
            log("Стадия 1: нормализую видео до 480p и достаю аудио.")
            pipeline.stage_normalize(manifest, video, log)
            log(f"Стадия 1б: загружаю Whisper {whisper_model} и распознаю речь.")
            transcriber = Transcriber(whisper_model)
            try:
                pipeline.stage_transcribe(manifest, transcriber, log)
            except Exception as exc:
                log(f"Речь не распознана ({exc}); продолжаю только по сценам.")
            finally:
                transcriber.unload()
            pipeline.stage_scenes(manifest, float(threshold), log)

        try:
            for status in self._run_threaded(work):
                yield gr.update(), gr.update(), status, str(folder), gr.update()
        finally:
            self._release_gpu(state)
        yield self._finish(folder)

    def run_analyze(self, video, state):
        if not video:
            raise gr.Error("Сначала загрузите видео.")
        folder = pipeline.project_dir_for(video)
        manifest = pipeline.Manifest(folder)
        if not manifest.done("scenes"):
            raise gr.Error("Сначала выполните стадии 1–2 (разбиение на сцены).")
        self._acquire_gpu(state)

        def work(log):
            log("Стадия 3: загружаю Qwen2.5-VL-7B и описываю персонажей по сценам.")
            vision = VisionLanguage()
            try:
                pipeline.stage_people(manifest, vision, log)
            finally:
                vision.unload()

        try:
            for status in self._run_threaded(work):
                yield gr.update(), gr.update(), status, str(folder), gr.update()
        finally:
            self._release_gpu(state)
        yield self._finish(folder)

    def run_translate(self, video, selected, state):
        if not video:
            raise gr.Error("Сначала загрузите видео.")
        folder = pipeline.project_dir_for(video)
        manifest = pipeline.Manifest(folder)
        ids = parse_choices(selected)
        if not ids:
            raise gr.Error("Выберите хотя бы одну сцену.")
        self._acquire_gpu(state)

        def work(log):
            log("Стадия 5: перевожу реплики на русский через Qwen2.5-VL-7B.")
            vision = VisionLanguage()
            try:
                pipeline.stage_translate(manifest, vision, ids, log)
            finally:
                vision.unload()

        try:
            for status in self._run_threaded(work):
                yield gr.update(), gr.update(), status, str(folder), gr.update()
        finally:
            self._release_gpu(state)
        yield self._finish(folder)

    def run_assign(self, video, selected, character, swap_model):
        if not video:
            raise gr.Error("Сначала загрузите видео.")
        if not character:
            raise gr.Error("Загрузите картинку персонажа.")
        folder = pipeline.project_dir_for(video)
        manifest = pipeline.Manifest(folder)
        ids = parse_choices(selected)
        if not ids:
            raise gr.Error("Выберите сцены для замены.")
        for scene in manifest.data["scenes"]:
            if scene["id"] in ids:
                scene["replace_image"] = character
                scene["swap_model"] = SWAP_MODEL_LABELS[swap_model]
                scene.pop("swap_frame", None)
                scene.pop("swapped_clip", None)
        manifest.save()
        return f"Замена назначена сценам: {', '.join(f'S{i:02d}' for i in ids)}.", scene_rows(manifest)

    def run_frames(self, video, selected, swap_steps, state):
        if not video:
            raise gr.Error("Сначала загрузите видео.")
        folder = pipeline.project_dir_for(video)
        manifest = pipeline.Manifest(folder)
        ids = [s["id"] for s in manifest.data["scenes"] if s.get("replace_image")
               and (not selected or f"S{s['id']:02d}" in selected)]
        if not ids:
            raise gr.Error("Сначала назначьте замену сценам.")
        self._acquire_gpu(state)

        def work(log):
            pipeline.stage_swap_frames(manifest, self.api_session, ids, log, int(swap_steps))

        try:
            for status in self._run_threaded(work):
                yield gr.update(), gr.update(), status, str(folder), gr.update()
        finally:
            self._release_gpu(state)
        yield self._finish(folder)

    def run_viggle(self, video, selected, resolution, state):
        if not video:
            raise gr.Error("Сначала загрузите видео.")
        folder = pipeline.project_dir_for(video)
        manifest = pipeline.Manifest(folder)
        ids = [s["id"] for s in manifest.data["scenes"] if s.get("swap_frame")
               and (not selected or f"S{s['id']:02d}" in selected)]
        if not ids:
            raise gr.Error("Сначала создайте новые кадры (6а).")
        self._acquire_gpu(state)

        def work(log):
            pipeline.stage_viggle(manifest, self.api_session, ids, resolution, log)

        try:
            for status in self._run_threaded(work):
                yield gr.update(), gr.update(), status, str(folder), gr.update()
        finally:
            self._release_gpu(state)
        yield self._finish(folder)

    def run_assign_voice(self, video, selected, voice):
        if not video:
            raise gr.Error("Сначала загрузите видео.")
        if not voice:
            raise gr.Error("Загрузите mp3 с голосом персонажа.")
        folder = pipeline.project_dir_for(video)
        manifest = pipeline.Manifest(folder)
        ids = parse_choices(selected)
        if not ids:
            raise gr.Error("Выберите сцены.")
        for scene in manifest.data["scenes"]:
            if scene["id"] in ids:
                scene["voice_sample"] = voice
                scene.pop("dub_audio", None)
                scene.pop("dubbed_clip", None)
        manifest.save()
        return f"Голос назначен сценам: {', '.join(f'S{i:02d}' for i in ids)}.", scene_rows(manifest)

    def run_voice(self, video, selected, state):
        if not video:
            raise gr.Error("Сначала загрузите видео.")
        folder = pipeline.project_dir_for(video)
        manifest = pipeline.Manifest(folder)
        ids = [s["id"] for s in manifest.data["scenes"] if s.get("voice_sample") and s.get("ru")
               and (not selected or f"S{s['id']:02d}" in selected)]
        if not ids:
            raise gr.Error("Нужны сцены с переводом и назначенным голосом.")
        self._acquire_gpu(state)

        def work(log):
            pipeline.stage_voice(manifest, self.api_session, ids, log)

        try:
            for status in self._run_threaded(work):
                yield gr.update(), gr.update(), status, str(folder), gr.update()
        finally:
            self._release_gpu(state)
        yield self._finish(folder)

    def run_lipsync(self, video, selected, resolution, lipsync_steps, state):
        if not video:
            raise gr.Error("Сначала загрузите видео.")
        folder = pipeline.project_dir_for(video)
        manifest = pipeline.Manifest(folder)
        ids = [s["id"] for s in manifest.data["scenes"] if s.get("dub_audio")
               and (not selected or f"S{s['id']:02d}" in selected)]
        if not ids:
            raise gr.Error("Сначала озвучьте сцены (7а).")
        self._acquire_gpu(state)

        def work(log):
            pipeline.stage_lipsync(manifest, self.api_session, ids, resolution, int(lipsync_steps), log)

        try:
            for status in self._run_threaded(work):
                yield gr.update(), gr.update(), status, str(folder), gr.update()
        finally:
            self._release_gpu(state)
        yield self._finish(folder)

    def run_assemble(self, video):
        if not video:
            raise gr.Error("Сначала загрузите видео.")
        folder = pipeline.project_dir_for(video)
        manifest = pipeline.Manifest(folder)
        if not any(s.get("swapped_clip") or s.get("dubbed_clip") for s in manifest.data["scenes"]):
            raise gr.Error("Нет готовых сцен. Сначала выполните 6б или 7б.")
        for status in self._run_threaded(lambda log: pipeline.stage_assemble(manifest, log)):
            yield status, gr.update()
        yield status, cleanup_label(folder)

    def run_cancel(self):
        return "Задача отменена." if pipeline.cancel_current() else "Сейчас нечего отменять."

    def run_reset_gpu(self, state):
        self._clear_gpu_status(state)
        return "Блокировка GPU сброшена." if not self._gpu_busy_with_other_work() else \
            "Блокировка сброшена, но видеокарту всё ещё занимает другой процесс."

    def run_cleanup(self, video):
        if not video:
            return "Видео не выбрано.", gr.update(value="Очистить временные файлы: 0 (0.0 МБ)")
        folder = pipeline.project_dir_for(video)
        count, freed = pipeline.clean_temp(folder)
        return f"Удалено временных файлов: {count}, освобождено {freed / 1048576:.1f} МБ.", cleanup_label(folder)

    def run_clean_all(self):
        count, freed = pipeline.clean_all_projects()
        return f"Очищено временных файлов: {count}, освобождено {freed / 1048576:.1f} МБ.", \
            gr.update(value="Очистить временные файлы: 0 (0.0 МБ)")
