# Translation Studio: recognition, translation, dubbing, lip-sync and character replacement.


import inspect
import json
import threading
from contextvars import copy_context
import time
import traceback
import uuid
from pathlib import Path
from html import escape

import gradio as gr

from shared.utils.plugins import WAN2GPPlugin
from shared.utils.process_locks import acquire_GPU_ressources, any_GPU_process_running, release_GPU_ressources
from contextlib import contextmanager, nullcontext
from shared.utils.generation_state import set_generation_state

from .studio import editor, media_import, pipeline, progress, review, soundtrack
from .studio.worker_runner import run as run_worker
from .studio.acceleration import UncensoredTranslator
from .studio.progress import Stage, Tracker, options, panel
from .studio.diagnostics import record, LOG_PATH, CALL_ID

PlugIn_Name = "Translation Studio 1.5.1"
PlugIn_Id = "SceneStudio"
TABLE_HEADERS = ["Сцена", "Начало", "Конец", "Длит., с", "Язык", "Людей", "Персонажи", "Перевод", "Замена", "Голос", "Озвучка"]
WHISPER_MODELS = ["medium", "large-v3", "base"]
TRANSLATORS={'Qwen3.5 4B · без цензуры, понимает контекст':'uncensored','NLLB 600M · быстро, дословно':'nllb','Qwen3 4B · контекстный перевод':'qwen3','Qwen VL 7B · совместимый режим':'qwen','Gemma 2B · совместимый режим':'gemma'}
DEFAULT_TRANSLATOR=list(TRANSLATORS)[0 if UncensoredTranslator.available() else 1]
PREVIEW_STYLE = """<style>
#ss-video, #ss-result { min-width:0!important; }
#ss-video video, #ss-result video { max-height:340px; width:100%; object-fit:contain; }
#ss-main-actions button { min-height:52px; font-size:1.02em; }
#ss-all button { min-height:60px; font-size:1.15em; }
#ss-steps { display:flex; gap:8px; flex-wrap:wrap; margin:2px 0 6px; }
#ss-steps .ss-step { flex:1 1 150px; padding:8px 12px; border:1px solid var(--border-color-primary,#444); border-radius:8px; background:var(--block-background-fill,#1b1f27); }
#ss-steps .ss-step.done { border-color:#4caf50; }
#ss-steps .ss-step.active { border-color:var(--color-accent,#4a9eff); box-shadow:0 0 0 1px var(--color-accent,#4a9eff) inset; }
#ss-steps .ss-step small { display:block; opacity:.75; margin-top:2px; }
.scene-studio-char .image-container, .scene-studio-char .upload-container { height:200px!important; }
.scene-studio-char img { max-height:180px; width:auto; object-fit:contain; margin:auto; }
""" + progress.CSS + editor.CSS + "</style>"
SWAP_MODEL_LABELS = {
    "Qwen Image 2.1 7B · обычное фото": "qwen_photo",
    "Qwen Image 2.1 Viggle Swap · лист персонажа": "viggle_image_swap",
    "MiniMax H3-Image Pruned 20B": "minimax_h3_image",
}
LIPSYNC_ENGINES=['MuseTalk 1.5 · быстро, RTX 3060','InfiniteTalk · медленно, генерация всего кадра']
FACE_CHOICES={'Основное лицо':'main','Лицо слева':'left','Лицо справа':'right'}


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
            ('свой образец' if scene.get('voice_sample') else 'по репликам' if any(s.get('voice_override') for s in scene.get('segments',[]))
             else 'оригинальные' if any(s.get('original_voice_sample') for s in scene.get('segments',[])) else '—'), "да" if scene.get("dub_audio") else "—",
        ])
    return rows


def scene_choices(manifest):
    return [f"S{scene['id']:02d}" for scene in manifest.data.get("scenes", [])]


def parse_choices(values):
    return [int(v[1:]) for v in (values or []) if v.startswith("S")]


def dashboard_html(video):
    """Four steps of a dub, and which one is next."""
    steps = [["Видео", "загрузите файл", False], ["Перевод", "шаг 1", False], ["Озвучка", "шаг 2", False], ["Готовый фильм", "сохранится в outputs", False]]
    if video:
        try:
            manifest = pipeline.Manifest(pipeline.project_dir_for(video))
            scenes = manifest.data.get("scenes", [])
            lines = sum(len(s.get("segments", [])) for s in scenes)
            translated = sum(sum(bool(str(t).strip()) for t in s.get("ru", [])) for s in scenes)
            voiced = sum(bool(s.get("dub_audio")) for s in scenes)
            final = manifest.data.get("assembled")
            steps[0][1:] = [fmt_time(manifest.data["probe"]["duration"]) if manifest.data.get("probe") else "загружено", True]
            steps[1][1:] = [f"{translated} из {lines} реплик" if lines else "речь не найдена" if scenes else "нажмите шаг 1", bool(lines) and translated == lines]
            steps[2][1:] = [f"{voiced} из {len(scenes)} сцен" if voiced else "нажмите шаг 2" if translated else "после перевода", bool(scenes) and voiced == len(scenes)]
            if final and Path(final).is_file():
                steps[3][1:] = [Path(final).name, True]
        except (OSError, ValueError, TypeError, KeyError):
            steps[0][1] = "подготовка проекта…"
    html, active = [], False
    for number, (title, sub, done) in enumerate(steps, 1):
        state = "done" if done else "" if active else "active"
        active = active or not done
        html.append(f"<div class='ss-step {state}'><b>{'✓' if done else number} · {title}</b><small>{escape(sub)}</small></div>")
    return "<div id='ss-steps'>" + "".join(html) + "</div>"


def plan_prepare(manifest, video, whisper_model="medium", review=True, translator=None, redo=False):
    """Stages of step 1 with their amount of work; finished ones are marked."""
    probe = manifest.data.get("probe") or pipeline.ff.probe(video)
    length = float(probe["duration"])
    scenes = manifest.data.get("scenes", [])
    heard = manifest.done("transcribe")
    lines = sum(len(s.get("segments", [])) for s in scenes) if scenes else len(manifest.data.get("segments", [])) if heard else round(length/4.5)
    missing = lines if redo or not scenes else sum(map(pipeline.untranslated, scenes))
    translator = translator or TRANSLATORS[DEFAULT_TRANSLATOR]
    known = manifest.done("original_voices") or any(any(s.get("ru", [])) for s in scenes)
    stages = [Stage("normalize", length, cached=manifest.done("normalize")), Stage("asr", length, whisper_model, cached=heard)]
    if review and whisper_model != "large-v3":
        stages.append(Stage("review", length, cached=heard))
    return [*stages, Stage("scenes", length, cached=manifest.done("scenes")),
            background_stage(manifest, known) if scenes else Stage("background", length*.7), Stage("voices", length, cached=known),
            Stage("translate", missing, translator, cached=bool(scenes) and not missing)]


COUNT_VOICES = 'Определить автоматически'


def voice_count(choice):
    return int(choice) if str(choice or '').isdigit() else None


def needs_voices(manifest, ids):
    return not manifest.done("original_voices") and any(
        not s.get("voice_sample") and any(not g.get("original_voice_sample") and not g.get("voice_override") for g in s.get("segments", []))
        for s in manifest.data["scenes"] if s["id"] in ids)


def background_seconds(manifest):
    """Length of the film whose voices are still to be separated."""
    from .studio.background_worker import missing
    done = manifest.data.get('background') or {}
    try:
        known = done.get('regions', []) if done.get('source') == soundtrack.source_stamp(manifest) else []
    except (OSError, KeyError):
        known = []
    return sum(b-a for a, b in missing(known, float(manifest.data['probe']['duration'])))


def voice_warning(manifest):
    """The film was made without the separation: the user must learn it here, not from the film."""
    if not manifest.data['probe'].get('has_audio', True) or soundtrack.background_ready(manifest):
        return ''
    return '\nВнимание: оригинальный голос не удалось убрать, он только приглушён. Нажмите шаг 2 ещё раз; если не поможет, скачайте журнал.'


def background_stage(manifest, later=False):
    return Stage("background", background_seconds(manifest), cached=later or not manifest.data["probe"].get("has_audio", True) or soundtrack.background_ready(manifest))


def assemble_stage(manifest, lipsync=False):
    changed = lipsync or any(s.get("swapped_clip") for s in manifest.data["scenes"])
    probe, source = manifest.data["probe"], manifest.data.get("source")
    return film_stage(probe, source if source and Path(source).is_file() else manifest.data.get("video", "missing"), changed)


def film_stage(probe, source, changed=False):
    if not changed and Path(source).is_file() and pipeline.ff.plays_everywhere(source, 60):
        way = "copy"
    else:
        way = ("gpu-" if pipeline.ff.nvenc_available() else "") + ("parts" if changed else "film") + ("-hd" if min(probe.get("width", 1280), probe.get("height", 720)) > 800 else "")
    return Stage("assemble", float(probe["duration"]), way)


def plan_dub(manifest, ids, lipsync=False, engine=LIPSYNC_ENGINES[0]):
    """Stages of step 2. Only lines and scenes that changed count as work."""
    length = float(manifest.data["probe"]["duration"])
    scenes = [s for s in manifest.data["scenes"] if s["id"] in ids]
    pending = {i: n for i, n in pipeline.pending_lines(manifest, ids).items() if n}
    stages = [background_stage(manifest)] + ([Stage("voices", length)] if needs_voices(manifest, ids) else [])
    stages.append(Stage("tts", sum(pending.values()), "omnivoice", parts=pending, cached=not pending and all(s.get("dub_audio") for s in scenes)))
    if lipsync:
        fast = engine.startswith("MuseTalk")
        todo = [s for s in scenes if s["id"] in pending or not s.get("dubbed_clip") or not s.get("dub_audio") or fast != bool(s.get("fast_lipsync"))]
        parts = {s["id"]: s["end"]-s["start"] if fast else len(pipeline.windows_for(s, manifest.data['probe']['fps'], 3.2)) for s in todo}
        stages.append(Stage("lipsync" if fast else "infinitetalk", sum(parts.values()), parts=parts, cached=not todo))
    return [*stages, assemble_stage(manifest, lipsync)]


def translated(manifest):
    return [s["id"] for s in manifest.data.get("scenes", []) if any(str(t).strip() for t in s.get("ru") or [])]


def review_allowed():
    """DeepSeek may be asked without another question: there is a key and the user's consent."""
    return review.load_consent() and bool(review.load_key())


def plan_all(manifest, video, whisper_model="medium", check=True, translator=None, redo=False, lipsync=False, engine=LIPSYNC_ENGINES[0], checked=None):
    """Stages of «Сделать всё сразу»: step 1, DeepSeek, the best variants, step 2. A new film is estimated by its length."""
    checked = review_allowed() if checked is None else checked
    first = plan_prepare(manifest, video, whisper_model, check, translator, redo)
    ids = [] if redo else translated(manifest)
    lines = next(s.units for s in first if s.kind == "translate")
    if ids:
        unseen = len(review.unchecked(manifest))+lines
        second = plan_dub(manifest, ids, lipsync, engine)
        if lines or (checked and (unseen or review.undecided(manifest))):  # there will be something new to say
            second = [Stage("tts", max(s.units, lines, 1), "omnivoice") if s.kind == "tts" and s.state == "cached" else s for s in second]
    else:
        probe = manifest.data.get("probe") or pipeline.ff.probe(video)
        length, unseen, second = float(probe["duration"]), lines, [Stage("tts", lines, "omnivoice")]
        if lipsync:
            second.append(Stage("lipsync", length*.7) if engine.startswith("MuseTalk") else Stage("infinitetalk", max(1, round(length*.7/3.2))))
        second.append(film_stage(probe, manifest.data.get("source") or video, lipsync))
    known = {s.kind for s in second}
    first = [s for s in first if s.kind not in known]  # step 2 knows better whether the background and the voices are ready
    return [*first, *([Stage("advice", unseen, cached=not unseen)] if checked else []), *second]


def seconds_left(stages):
    return sum(s.predicted()[0] for s in stages if s.state == "todo")


def everything(manifest, video, recommended=False):
    how = ("DeepSeek проверит перевод, лучшие варианты встанут сами, затем озвучка и готовый фильм." if review_allowed() else
           "Перевод, озвучка и готовый фильм без остановок. Чтобы по пути перевод проверял DeepSeek, введите ключ и дайте согласие в разделе «Проверка перевода».")
    return ("Сделать всё сразу", how+" Каждую реплику потом можно поправить.", seconds_left(plan_all(manifest, video)), recommended)


def next_steps(video):
    """Options after the current state: (action, explanation, seconds, recommended)."""
    if not video:
        return [("Загрузите видео", "Перетащите файл в окно «Исходное видео».", None, True),
                ("Продолжите сохранённый проект", "Выберите его в списке под окном результата.", None, False)]
    manifest = pipeline.Manifest(pipeline.project_dir_for(video))
    scenes = manifest.data.get("scenes", [])
    if not scenes:
        stages = plan_prepare(manifest, video)
        steps = [everything(manifest, video, True), ("1 · Распознать и перевести", "Если хотите сами просмотреть перевод до озвучки. Плагин найдёт речь, определит голоса и переведёт реплики.", seconds_left(stages), False)]
        if stages[0].units > 180:
            steps.append(("Сначала попробовать на фрагменте", "В разделе «Сцены и обрезка» оставьте 1–2 минуты: результат будет быстрее.", None, False))
        return steps
    swap = ("Заменить персонажа", "Раздел «Замена персонажа»: фото, кадры, затем движение.", None, False)
    if any(s.get("swap_frame") and not s.get("swapped_clip") for s in scenes):
        swap = ("Перенести движение", "Кадры с персонажем готовы. Проверьте их в разделе «Замена персонажа».", None, True)
    elif any(s.get("swapped_clip") for s in scenes) and not manifest.data.get("assembled"):
        swap = ("Собрать без новой озвучки", "Персонаж заменён. Кнопка в разделе «Замена персонажа».", None, False)
    if not any(s.get("segments") for s in scenes):
        return [(*swap[:3], True), ("Загрузить другое видео", "В этом речь не найдена.", None, False)]
    total, empty = sum(len(s.get("segments", [])) for s in scenes), sum(map(pipeline.untranslated, scenes))
    if empty >= max(3, total*.1) or any(s.get("segments") and pipeline.untranslated(s) == len(s["segments"]) for s in scenes):
        return [("1 · Распознать и перевести", f"Переведено реплик: {total-empty} из {total}. Готовые останутся как есть, продолжу с остальных.", seconds_left(plan_prepare(manifest, video)), True)]
    ids = [s["id"] for s in scenes if any(str(t).strip() for t in s.get("ru", []))]
    rows = pipeline.editor_rows(manifest)
    doubtful = sum(bool(r[5]) for r in rows)
    rushed = sum("Слишком длинно" in r[5] for r in rows)
    plain, synced = seconds_left(plan_dub(manifest, ids)), seconds_left(plan_dub(manifest, ids, True))
    film, open_questions = manifest.data.get("assembled"), review.undecided(manifest)
    if open_questions:
        return [(f"Разберите варианты перевода: {open_questions}", "Они под репликами; фильтр «Только отмеченные для проверки» покажет только нужные. Некогда — нажмите над таблицей «Поставить лучшие варианты».", None, True),
                ("Сделать всё сразу", "Лучшие варианты встанут сами, затем озвучка и готовый фильм.", seconds_left(plan_all(manifest, video)), False),
                ("2 · Озвучить и собрать видео", "Можно и сейчас: неразобранные реплики прозвучат со старым переводом. Запишутся только изменённые.", plain, False)]
    if film and Path(film).is_file():
        steps = [("Посмотрите фильм", "Он в окне результата вверху страницы и в папке outputs.", None, not rushed)]
        if rushed:
            steps.append((f"Сократите слишком длинные реплики: {rushed}", "Они отмечены под переводом. Укоротите перевод и повторите шаг 2.", None, True))
        steps.append(("Исправить отдельные реплики", "Измените перевод или голос в таблице и нажмите «2 · Озвучить и собрать видео». Заново запишутся только они.", None, False))
        if not manifest.data.get("assembled_lipsync"):
            steps.append(("Добавить синхронизацию губ", "Включите «Синхронизировать губы» и повторите шаг 2. Быстрая проба на 7 секунд есть в разделе «Настройки моделей».", synced, False))
        return [*steps, swap] if swap[3] else steps
    again = any(s.get("speech_lines") for s in scenes)
    check = f"Отмечено мест: {doubtful}, они выделены оранжевым под переводом; фильтр над таблицей покажет только их." if doubtful else "Поправьте неточности прямо в ячейках, правки сохраняются сами."
    steps = [] if again else [("Проверьте перевод в таблице", check, None, True)]
    if not again and not manifest.data.get("reviewed"):
        steps.append(("Проверить перевод нейросетью", "DeepSeek найдёт реплики, где теряется смысл или шутка, и предложит варианты. Раздел «Проверка перевода» под таблицей.", None, False))
    if not again and review_allowed() and review.unchecked(manifest):
        steps.append(everything(manifest, video))
    steps.append(("2 · Озвучить и собрать видео", "Заново запишутся только изменённые реплики." if again else "Русская речь голосами из видео, затем сборка фильма.", plain, again))
    steps.append(("То же с синхронизацией губ", "Включите «Синхронизировать губы» перед шагом 2.", synced, False))
    if not again:
        if manifest.data.get("translator", "nllb") == "nllb" and UncensoredTranslator.available():
            steps.append(("Перевести заново точнее и без цензуры", "В «Настройках моделей» выберите Qwen3.5, включите «Перевести всё заново» и повторите шаг 1.",
                          seconds_left(plan_prepare(manifest, video, translator="uncensored", redo=True)), False))
        steps.append(("Сменить голос реплики", "Нажмите имя персонажа в строке. Чтобы сменить сразу много реплик, отметьте их слева.", None, False))
    return [*steps, swap] if swap[3] else steps


def next_steps_html(video):
    try:
        return options(sorted(next_steps(video), key=lambda step: not step[3]))  # the advice comes first
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:  # advice must never break a finished task
        record("next_steps", "error", error=str(exc))
        return ""


class TaskLog:
    """Log of a running task that also moves its progress panel."""

    def __init__(self, logs, tracker):
        self.logs, self.tracker = logs, tracker

    def __call__(self, message):
        pipeline.check_cancelled()
        self.logs.append(str(message))
        if self.tracker:
            self.tracker.message(str(message))
        record("worker", "progress", message=str(message))

    def stage(self, kind, **details):
        pipeline.check_cancelled()
        if self.tracker:
            self.tracker.stage(kind, **details)

    def skip(self, kind):
        if self.tracker:
            self.tracker.skip(kind)

    def resize(self, kind, units):
        if self.tracker:
            self.tracker.resize(kind, units)


def preview_gallery(video):
    """Return storyboard frames with compact scene/character captions."""
    if not video:
        return []
    try:
        manifest = pipeline.Manifest(pipeline.project_dir_for(video))
        previews = manifest.folder / "preview"
        result = []
        for scene in manifest.data.get("scenes", []):
            frame = previews / f"scene_{scene['id']:03d}.png"
            if not frame.is_file():
                continue
            characters = scene.get("characters") or []
            names = [c.get("appearance", "персонаж") for c in characters if isinstance(c, dict)]
            caption = f"S{scene['id']:02d} · {fmt_time(scene['start'])}–{fmt_time(scene['end'])}"
            if names:
                caption += "\n" + " · ".join(names[:3])
            elif scene.get("people"):
                caption += f"\nЛюдей в кадре: {scene['people']}"
            result.append((str(frame), caption))
            replacement = scene.get('swap_frame')
            if replacement and Path(replacement).is_file():
                result.append((replacement, f"S{scene['id']:02d} · готовый кадр замены"))
        return result
    except (OSError, ValueError, TypeError):
        return []


class SceneStudioPlugin(WAN2GPPlugin):
    def setup_ui(self):
        self.request_component("state")
        self.api_session = None
        scripts = Path(__file__).parent / 'studio'
        self.add_custom_js((scripts / 'upload.js').read_text(encoding='utf-8').replace('__EXTENSIONS__', ' '.join(media_import.EXTENSIONS)))
        self.add_custom_js((scripts / 'editor.js').read_text(encoding='utf-8'))
        self.add_tab(tab_id=PlugIn_Id, label=PlugIn_Name, component_constructor=self.create_ui)

    def create_ui(self, api_session=None):
        self.api_session = api_session
        state = self.state
        gr.HTML(PREVIEW_STYLE, padding=False)
        dashboard = gr.HTML(value=dashboard_html(None), padding=False)
        with gr.Row():
            with gr.Column(elem_id="ss-video"):
                video = gr.Video(label="Исходное видео", sources=["upload"], height=360)
                source_info = gr.Markdown('Загрузите видео или откройте сохранённый проект.')
                import_note = gr.HTML('', elem_id='ss-import', padding=False)
            with gr.Column(elem_id="ss-result"):
                result_video = gr.Video(label='Результат', height=360, interactive=False)
                saved_project = gr.Dropdown(choices=pipeline.project_choices(), value=None, label='Продолжить сохранённый проект')
        lipsync_on = gr.Checkbox(value=False, label='Синхронизировать губы', info='Шаг 2 займёт заметно больше времени.')
        with gr.Row(elem_id="ss-all"):
            all_btn = gr.Button("Сделать всё сразу", variant="primary", scale=1)
        with gr.Row(elem_id="ss-main-actions"):
            prepare_btn = gr.Button("1 · Распознать и перевести", variant="secondary", scale=3)
            dub_btn = gr.Button("2 · Озвучить и собрать видео", variant="secondary", scale=3)
            cancel_btn = gr.Button("Остановить", variant="stop", scale=1)
        live = gr.HTML(value=self.idle_panel(None), padding=False, elem_id="ss-live")
        with gr.Accordion('Подробный журнал', open=False):
            status = gr.Textbox(show_label=False, container=False, lines=6, max_lines=14, autoscroll=True, interactive=False, placeholder='Здесь появятся сообщения моделей.')

        with gr.Row(elem_id='ss-lines-head'):
            gr.Markdown('### Реплики\nНажмите имя в строке, чтобы сменить говорящего; отметьте несколько строк слева, чтобы сменить сразу всем. Перевод правится на месте, Enter переходит к следующей реплике. Всё сохраняется само.')
            find_voices_btn = gr.Button('Определить голоса заново', scale=0, min_width=270, size='md')
        lines = gr.HTML(editor.render(), elem_id='ss-lines', padding=False)
        edits = gr.Textbox('', elem_id='ss-edits', elem_classes='ss-hidden', container=False, show_label=False)
        answer = gr.Textbox('', elem_id='ss-answer', elem_classes='ss-hidden', container=False, show_label=False)

        asked = gr.Textbox('', elem_id='ss-ask', elem_classes='ss-hidden', container=False, show_label=False)
        suggest_btn = gr.Button('Варианты перевода', elem_id='ss-ask-go', elem_classes='ss-hidden')
        with gr.Accordion('Проверка перевода', open=False) as review_box:
            gr.Markdown('DeepSeek прочитает перевод и отметит реплики, где под вопросом смысл, время, род или шутка. Под каждой появятся варианты: нажмите подходящий, поправьте его или оставьте как есть. Кнопка «Поставить лучшие варианты» над таблицей выберет за вас. '
                        'Чтобы получить варианты только для некоторых реплик, отметьте их в таблице слева и нажмите там «Варианты перевода».\n\n'
                        '**Что уходит в интернет:** название видео, реплики, имена персонажей и перевод. Видео и звук остаются на компьютере. Услуга платная, по вашему ключу; для ролика на 10 минут это обычно до нескольких центов.')
            consent = gr.Checkbox(value=review.load_consent(), label='Разрешаю отправлять текст моих видео в DeepSeek', info='Запоминается для всех видео. С галочкой DeepSeek проверяет перевод и при «Сделать всё сразу».')
            review_btn = gr.Button('Проверить весь перевод')
            with gr.Row():
                review_key = gr.Textbox('', type='password', label='Ключ DeepSeek', placeholder='sk-…', info=self.key_state(), scale=4)
                save_key_btn = gr.Button('Сохранить ключ', scale=1)

        with gr.Accordion('Свой образец голоса и произношение', open=False):
            with gr.Row():
                voice = gr.Audio(label="Свой образец голоса · 10–30 секунд чистой речи", type="filepath", sources=["upload"])
                with gr.Column():
                    gr.Markdown('Озвучит выбранные сцены вашим образцом. Без файла вернутся голоса из видео.')
                    voice_assign_btn = gr.Button("Применить образец к выбранным сценам")
            pronunciation = gr.Dataframe(headers=['Написано в переводе','Произносить как'], datatype=['str','str'], type='array', interactive=True,
                                         row_count=(2,'dynamic'), col_count=(2,'fixed'), label='Произношение имён и терминов · сохраняется само')

        with gr.Accordion('Сцены и обрезка', open=False):
            with gr.Row():
                trim_start = gr.Number(value=0, minimum=0, label='Начало, секунд')
                trim_end = gr.Number(value=0, minimum=0, label='Конец, секунд')
                trim_btn = gr.Button('Оставить только этот фрагмент')
            table = gr.Dataframe(headers=TABLE_HEADERS, datatype=["str"] * 11, interactive=False, label="Состояние сцен", wrap=True)
            with gr.Row():
                selected = gr.CheckboxGroup(choices=[], value=[], label="Сцены для озвучки и замены персонажа", scale=5)
                select_all_btn = gr.Button("Выбрать все", scale=1)

        with gr.Accordion('Замена персонажа', open=False):
            gr.Markdown('Для дубляжа не нужна. Загрузите фото, создайте кадры, проверьте их и перенесите движение.')
            with gr.Row():
                character = gr.Image(label="Фото персонажа", type="filepath", sources=["upload"], height=200, elem_classes="scene-studio-char")
                preview = gr.Gallery(label="Кадры сцен и замены", columns=3, height=260, object_fit="contain", visible=False)
            with gr.Row():
                swap_model = gr.Dropdown(choices=list(SWAP_MODEL_LABELS), value=list(SWAP_MODEL_LABELS)[0], label="Модель кадра")
                swap_steps = gr.Slider(4, 40, value=20, step=1, label="Шаги кадра", info="Обычное фото: 20–40. Лист персонажа: 6.")
                resolution = gr.Dropdown(choices=list(pipeline.VIDEO_RESOLUTIONS), value=list(pipeline.VIDEO_RESOLUTIONS)[1], label="Разрешение видео", info="Для RTX 3060: 640×368.")
            with gr.Row():
                analyze_btn = gr.Button("Описать людей в кадре")
                frames_btn = gr.Button("Создать кадры с персонажем")
                viggle_btn = gr.Button("Перенести движение")
                assemble_btn = gr.Button("Собрать без новой озвучки")

        with gr.Accordion('Настройки моделей', open=False):
            with gr.Row():
                whisper_model = gr.Dropdown(choices=WHISPER_MODELS, value="medium", label="Распознавание речи", info="Для нового видео.")
                review_asr = gr.Checkbox(value=True, label='Перепроверять неразборчивые места', info='Моделью large-v3, до перевода.')
                speaker_count = gr.Dropdown(choices=[COUNT_VOICES, *map(str, range(1, 13))], value=COUNT_VOICES, label='Сколько голосов искать', info='Число нужно, только если плагин ошибся: выберите и нажмите «Определить голоса заново».')
                original_voice = gr.Dropdown(choices=list(soundtrack.KEEP.values()), value=soundtrack.KEEP['sounds'], label='Оригинальный голос в фильме', info='Музыка и шумы остаются всегда. Сменили выбор — нажмите шаг 2, фильм соберётся заново без новой озвучки.')
                translator_mode = gr.Dropdown(choices=list(TRANSLATORS), value=DEFAULT_TRANSLATOR, label='Переводчик', info='Qwen3.5 лучше передаёт сленг, NLLB в несколько раз быстрее.')
                redo_all = gr.Checkbox(value=False, label='Перевести всё заново', info='На один запуск шага 1. Ваши правки перевода будут заменены.')
                threshold = gr.Slider(0.1, 0.8, value=0.35, step=0.05, label="Чувствительность смены сцены", info="Меньше — больше сцен. Для нового видео.")
            with gr.Row():
                lipsync_engine = gr.Dropdown(choices=LIPSYNC_ENGINES, value=LIPSYNC_ENGINES[0], label='Модель синхронизации губ')
                lipsync_face = gr.Dropdown(choices=list(FACE_CHOICES), value='Основное лицо', label='Чьё лицо')
                lipsync_steps = gr.Slider(8, 27, value=12, step=1, label="Шаги InfiniteTalk", info="Для MuseTalk не используются.")
            preview_lipsync_btn = gr.Button('Проба синхронизации губ · 7 секунд')
            preview_video = gr.Video(label='Проба: проверьте лицо и губы', height=360, interactive=False, visible=False)

        with gr.Accordion('Обслуживание', open=False):
            with gr.Row():
                log_btn = gr.Button('Скачать журнал')
                clean_all_btn = gr.Button("Удалить временные файлы")
                reset_gpu_btn = gr.Button("Освободить видеокарту после сбоя")
            log_file = gr.File(label='Журнал для диагностики', interactive=False, visible=False)

        outputs = [table, selected, status]
        dashboard_outputs = [dashboard, prepare_btn, dub_btn, all_btn]

        def noted(fn, index=0):
            """Show the text answer of a small action in the panel, next to what can be done now."""
            def run(video, *args):
                values = fn(video, *args)
                single = not isinstance(values, (tuple, list))
                values = [values] if single else list(values)
                values[index] = self.idle_panel(video, values[index]) if isinstance(values[index], str) else gr.update()
                return values[0] if single else values
            return run

        saved_project.focus(fn=lambda: gr.update(choices=pipeline.project_choices()), outputs=saved_project, queue=False)
        saved_project.input(fn=self.open_project, inputs=saved_project, outputs=video).then(fn=lambda: '', outputs=import_note, queue=False)

        def ready(fn):
            """A file that is still being converted or cannot be read counts as no video."""
            return lambda video, *args: fn(None if pipeline.import_needed(video) else video, *args)

        video.upload(fn=self.accept_video, inputs=video, outputs=[video, import_note], show_progress='hidden')

        def refresh(event):
            """Reload everything that a finished operation may have changed."""
            event = event.then(fn=ready(self.load_lines), inputs=video, outputs=lines, queue=False)
            event = event.then(fn=ready(self.refresh_dashboard), inputs=video, outputs=dashboard_outputs, queue=False)
            event = event.then(fn=ready(self.refresh_preview), inputs=video, outputs=preview, queue=False)
            return event.then(fn=ready(self.refresh_result), inputs=video, outputs=result_video, queue=False)

        refresh(video.change(fn=ready(self.source_details), inputs=video, outputs=[source_info,trim_start,trim_end,table,selected], queue=False))
        video.change(fn=ready(self.idle_panel), inputs=video, outputs=live, queue=False)
        video.change(fn=ready(self.load_pronunciation), inputs=video, outputs=pronunciation, queue=False)
        video.change(fn=lambda: gr.update(value=None,visible=False), outputs=preview_video, queue=False)

        edits.input(fn=self.edit_lines, inputs=[video,edits], outputs=[answer,live,lines,*dashboard_outputs], queue=False, show_progress='hidden', trigger_mode='multiple')
        pronunciation.input(fn=noted(self.save_pronunciation), inputs=[video,pronunciation], outputs=live, queue=False)
        select_all_btn.click(fn=self.select_all, inputs=video, outputs=selected, queue=False)
        selected.change(fn=lambda values: record('selection','change',scenes=values), inputs=selected, queue=False)
        log_btn.click(fn=lambda: gr.update(value=str(LOG_PATH) if LOG_PATH.exists() else None, visible=True), outputs=log_file, queue=False)

        root = gr.context.Context.root_block
        if root is not None:
            refresh(root.load(fn=self.follow, outputs=[video, live], show_progress='hidden', concurrency_limit=None))
            root.load(fn=review.load_consent, outputs=consent, show_progress='hidden', queue=False)

        def button_event(button, label, fn, inputs, fn_outputs, status_index):
            """Run a task: its panel and the button caption follow the progress."""
            idle_caption = button.value

            def wrapped(*args):
                skip = [gr.update()] * len(fn_outputs)
                # A second click must never touch the running task: it used to
                # release the GPU claimed by the first one.
                if pipeline.WORK_LOCK.locked():
                    gr.Info('Задача уже выполняется. Дождитесь завершения или нажмите «Остановить».')
                    record(label, 'ignored', reason='already_running')
                    yield (*skip, gr.update(), gr.update())
                    return
                call_id = uuid.uuid4().hex[:12]
                CALL_ID.set(call_id)
                self.tracker = None
                video = args[0] if args else None
                record(label, 'start', call_id=call_id, inputs=[str(a)[:300] for a in args if not isinstance(a, (dict, list))])
                yield (*skip, panel(f'{label} · Запускаю…', 'run'), gr.update(value='⏳ Запускаю…'))
                last_status, shown = "", None
                values = tuple(skip)
                try:
                    result = fn(*args)
                    if not inspect.isgenerator(result):
                        values = result if isinstance(result, (tuple, list)) else (result,)
                        text = str(values[status_index])
                        record(label,'complete',call_id=call_id,status=text)
                        yield (*values, self.idle_panel(video, text), gr.update(value=idle_caption))
                        return
                    for values in result:
                        values = values if isinstance(values, (tuple, list)) else (values,)
                        last_status = str(values[status_index]) if len(values) > status_index else last_status
                        tracker = self.tracker
                        if tracker is None or tracker.state not in ('running', 'stopping'):
                            continue  # the last payload is sent below, together with its result
                        view = (last_status, tracker.render(), tracker.caption())
                        if view != shown:
                            shown = view
                            yield (*values, view[1], gr.update(value=view[2]))
                except Exception as exc:
                    message = str(getattr(exc, 'message', exc))
                    stopped = pipeline.CANCEL.is_set()
                    record(label, 'error', call_id=call_id, error=message, traceback=traceback.format_exc())
                    values = list(skip)
                    values[status_index] = '\n'.join(filter(None, [last_status, message]))
                    if self.tracker:
                        self.tracker.finish_with('stopped' if stopped else 'error', message)
                        html = self.tracker.render(next_steps_html(video))
                    else:
                        html = panel(f'{label} · Не получилось', 'bad', text=message, extra=next_steps_html(video))
                    yield (*values, html, gr.update(value=idle_caption if stopped or not self.tracker else f"⚠ Повторить: {idle_caption}"))
                    return
                record(label, 'complete', call_id=call_id, status=last_status)
                # Keep the actual result in the final SSE payload. Gradio may
                # coalesce rapid yields, so an all-noop final tuple can hide
                # the completed scene table behind an earlier progress update.
                steps = next_steps_html(video)
                html = self.tracker.render(steps) if self.tracker else panel(f'{label} · Готово', 'ok', text=last_status, extra=steps)
                yield (*values, html, gr.update(value=f"✅ {idle_caption}"))

            return refresh(button.click(fn=wrapped, inputs=inputs, outputs=[*fn_outputs, live, button], show_progress='hidden', concurrency_limit=None))

        refresh(trim_btn.click(fn=self.run_trim, inputs=[video,trim_start,trim_end], outputs=[video,source_info,trim_btn], show_progress='hidden', concurrency_limit=None))
        button_event(prepare_btn, "Распознавание и перевод", self.run_prepare, [video, state, whisper_model, threshold, review_asr, speaker_count, translator_mode, redo_all], outputs, 2)
        prepare_btn.click(fn=lambda: False, outputs=[redo_all], show_progress='hidden', queue=False)  # it applies to one run
        button_event(all_btn, "Весь фильм", self.run_all, [video, edits, state, whisper_model, threshold, review_asr, speaker_count, translator_mode, redo_all, consent, lipsync_on, lipsync_engine, lipsync_face, resolution, lipsync_steps, original_voice], outputs, 2)
        all_btn.click(fn=lambda: False, outputs=[redo_all], show_progress='hidden', queue=False)
        button_event(dub_btn, "Озвучка", self.run_dub, [video, selected, edits, state, speaker_count, lipsync_on, lipsync_engine, lipsync_face, resolution, lipsync_steps, original_voice], outputs, 2)
        button_event(find_voices_btn, 'Поиск голосов', self.run_find_voices, [video,speaker_count,state], outputs, 2)
        for event in (save_key_btn.click(fn=self.save_review_key, inputs=review_key, outputs=review_key, queue=False, show_progress='hidden', api_name=False),
                      consent.input(fn=self.keep_consent, inputs=consent, queue=False, show_progress='hidden')):
            event.then(fn=ready(self.idle_panel), inputs=video, outputs=live, queue=False)  # the advice depends on both
        nobody = gr.State('')
        button_event(review_btn, 'Проверка перевода', self.run_review, [video, nobody, consent], outputs, 2)
        suggest_btn.click(fn=lambda allowed: gr.update() if allowed and review.load_key() else gr.update(open=True), inputs=consent, outputs=review_box, queue=False)
        button_event(suggest_btn, 'Варианты перевода', self.run_review, [video, asked, consent], outputs, 2)
        button_event(voice_assign_btn, "Образец голоса", self.run_assign_voice, [video, selected, voice], [status, table], 0)
        button_event(preview_lipsync_btn, 'Проба губ', self.run_preview_lipsync, [video,state,lipsync_face], [*outputs,preview_video], 2)
        button_event(analyze_btn, "Персонажи", self.run_analyze, [video, state], outputs, 2)
        button_event(frames_btn, "Кадры замены", self.run_frames, [video, selected, character, swap_steps, swap_model], outputs, 2)
        button_event(viggle_btn, "Перенос движения", self.run_viggle, [video, selected, resolution], outputs, 2)
        button_event(assemble_btn, "Сборка", self.run_assemble, [video, original_voice], outputs, 2)
        cancel_btn.click(fn=self.run_cancel, inputs=[video], outputs=[live], queue=False)
        reset_gpu_btn.click(fn=noted(lambda video, state: self.run_reset_gpu(state)), inputs=[video, state], outputs=[live])
        clean_all_btn.click(fn=noted(lambda video: self.run_clean_all()), inputs=[video], outputs=[live])

    tracker = None

    def idle_panel(self, video, note=''):
        """What is ready, what can be done next. A running task keeps its own panel."""
        if pipeline.WORK_LOCK.locked() and self.tracker:
            return self.tracker.render()
        try:
            title = self.source_project_status(video)
        except (OSError, ValueError, TypeError, KeyError):
            title = 'Подготавливаю проект…'
        done = title.startswith('Готов')
        return panel(title, 'ok' if done else '', text=note, extra=next_steps_html(video))

    @staticmethod
    def open_project(folder):
        if pipeline.WORK_LOCK.locked():raise gr.Error('Сначала остановите текущую задачу.')
        return SceneStudioPlugin.project_video(folder)

    @staticmethod
    def project_video(folder):
        if not folder:raise gr.Error('Выберите проект.')
        path=Path(folder).resolve()
        if not path.is_relative_to(pipeline.PROJECTS_DIR.resolve()) or not (path/'manifest.json').is_file():raise gr.Error('Проект не найден.')
        m=pipeline.Manifest(path)
        source=m.data.get('source')
        if not source or not Path(source).is_file():source=m.data.get('video')
        if not source or not Path(source).is_file():raise gr.Error('Исходное видео проекта недоступно. Загрузите файл повторно.')
        pipeline.bind_source(path,source)
        return source

    @staticmethod
    def source_project_status(video):
        if not video:return 'Начните с видео'
        m=pipeline.Manifest(pipeline.project_dir_for(video))
        scenes=m.data.get('scenes',[])
        if not scenes:return 'Видео загружено'
        if m.data.get('assembled') and Path(m.data['assembled']).is_file():return 'Готовый фильм собран'
        if any(s.get('speech_lines') for s in scenes):return 'Есть изменения: фильм нужно собрать заново'
        if any(any(s.get('ru',[])) for s in scenes):return 'Перевод готов'
        return 'Речь распознана' if any(s.get('segments') for s in scenes) else 'Речь в видео не найдена'

    @staticmethod
    def source_details(video):
        if not video:
            return 'Загрузите видео или откройте сохранённый проект.', 0, 0, [], gr.update(choices=[],value=[])
        info = pipeline.ff.probe(video)
        folder = pipeline.project_dir_for(video)
        manifest = pipeline.Manifest(folder)
        record('source_video','change',video=video,duration=info['duration'],project=str(folder))
        summary = f"{fmt_time(info['duration'])} · {info['width']}×{info['height']} · проект `{folder.name}`"
        return summary, 0, info['duration'], scene_rows(manifest), gr.update(choices=scene_choices(manifest),value=scene_choices(manifest))

    def accept_video(self, video):
        """An uploaded file: explain what is wrong with it, or turn an unusual format into MP4."""
        if not video:
            yield gr.update(), ''
            return
        name = Path(video).name
        try:
            plan = media_import.plan(video)
            if not pipeline.import_needed(video):
                yield gr.update(), panel('Видео открыто', 'stop', text=plan.warning) if plan.warning else ''
                return
            title = 'Переписываю видео в MP4 без потерь…' if plan.mode == 'copy' else 'Перевожу видео в MP4…'
            about = f'{plan.kind}. Так его сможет показать браузер и обработать плагин. Исходный файл не меняется.'
            started = time.monotonic()
            yield gr.update(), panel(title, 'run', 0, text=about)
            target, last = media_import.target_for(video, pipeline.PROJECTS_DIR / '_imports'), 0
            for share in media_import.convert(video, target, plan):
                now = time.monotonic()
                if now-last < .5:
                    continue
                last, spent = now, now-started
                facts = [('Прошло', progress.duration(spent))]
                if share > .02:
                    facts.append(('Осталось', '≈ ' + progress.duration(spent*(1-share)/share, True)))
                yield gr.update(), panel(title, 'run', int(share*100), facts, text=about)
            notes = [f'Было: {plan.kind}. ' + ('Картинка перенесена без изменений.' if plan.mode == 'copy' else 'Картинка пересохранена в высоком качестве.'), plan.sound, plan.warning]
            yield str(target), panel('Видео готово к работе', 'stop' if plan.warning else 'ok', text='\n'.join(filter(None, notes)))
        except media_import.UnreadableVideo as exc:
            record('import', 'refused', source=str(video), error=str(exc))
            yield None, panel('Видео не открыто', 'bad', text=str(exc))
        except OSError as exc:
            record('import', 'error', source=str(video), error=str(exc))
            yield None, panel('Видео не открыто', 'bad', text=f'«{name}»: {exc.strerror or exc}')

    def run_trim(self, video, start, end):
        yield gr.update(), gr.update(), gr.update(value='⏳ Обрезка · сохраняю фрагмент…')
        result = []
        try:
            if not video:
                raise gr.Error('Сначала загрузите видео.')
            def work(log):
                log(f'Точная обрезка: {float(start):.2f}–{float(end):.2f} с.')
                result.append(pipeline.trim_source(video,start,end))
            for message in self._run_threaded(work):
                yield gr.update(), message, gr.update(value='⏳ Обрезка · сохраняю фрагмент…')
            path = result[0]
            info = pipeline.ff.probe(path)
            yield path, f"**Фрагмент сохранён:** {fmt_time(info['duration'])} ({info['duration']:.2f} с). В обработку пойдёт только он.", gr.update(value='✅ Обрезка применена · 100%')
        except Exception as exc:
            record('precise_trim','error',error=str(exc),traceback=traceback.format_exc())
            yield gr.update(), f'Обрезка не применена: {exc}', gr.update(value='⚠ Обрезка · ошибка')

    @staticmethod
    def refresh_dashboard(video):
        try:
            steps = [step[0] for step in next_steps(video)]
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            steps = []
        def look(number):  # only the button that is useful now stands out
            return gr.update(variant='primary' if any(s.startswith(f'{number} ·') for s in steps) else 'secondary')
        whole = any(s.startswith('Сделать всё') for s in steps) and any(s.startswith('1 ·') for s in steps)  # nothing is done yet
        return dashboard_html(video), gr.update(variant='secondary') if whole else look(1), look(2), gr.update(variant='primary' if whole or not video else 'secondary')

    @staticmethod
    def refresh_preview(video):
        frames = preview_gallery(video)
        return gr.update(value=frames, visible=bool(frames), selected_index=0 if frames else None)

    @staticmethod
    def load_lines(video):
        return editor.render(pipeline.Manifest(pipeline.project_dir_for(video)) if video else None)

    def edit_lines(self, video, payload):
        """Autosave of the table. The page repeats a change until it is answered."""
        skip = [gr.skip()]*7
        try:
            number = json.loads(payload or '{}').get('n')
        except ValueError:
            number = None
        if not video or number is None:
            return skip
        if pipeline.WORK_LOCK.locked():
            return [json.dumps({'n': number, 'busy': True}), *skip[1:]]
        manifest = pipeline.Manifest(pipeline.project_dir_for(video))
        try:
            reply, words = editor.apply(manifest, payload)
        except (ValueError, KeyError, StopIteration, IndexError, TypeError) as exc:
            record('line_editor', 'error', error=repr(exc), payload=payload[:500])
            text = str(exc) if isinstance(exc, ValueError) else 'Правка не сохранена. Обновите страницу и повторите.'
            reply, words = {'n': number, 'done': 1 << 40, 'error': text, 'redraw': True}, text
        if not reply:
            return skip
        table = editor.render(pipeline.Manifest(manifest.folder)) if reply.get('redraw') else gr.skip()
        return [json.dumps(reply, ensure_ascii=False), self.idle_panel(video, words) if words else gr.skip(), table, *self.refresh_dashboard(video)]

    @staticmethod
    def load_pronunciation(video):
        if not video:return []
        m=pipeline.Manifest(pipeline.project_dir_for(video))
        return [[k,v] for k,v in m.data.get('pronunciation',{}).items()]

    @staticmethod
    def save_pronunciation(video,rows):
        if not video:raise gr.Error('Сначала загрузите видео.')
        if pipeline.WORK_LOCK.locked():raise gr.Error('Дождитесь завершения текущей задачи.')
        m=pipeline.Manifest(pipeline.project_dir_for(video))
        mapping={str(row[0]).strip():str(row[1]).strip() for row in (rows or []) if len(row)>=2 and row[0] and row[1]}
        if mapping!=m.data.get('pronunciation',{}):
            m.data['pronunciation']=mapping
            for scene in m.data['scenes']:pipeline.invalidate_dub(m,scene)
            m.save()
        return 'Произношение сохранено. Шаг 2 озвучит заново только затронутые реплики.'

    @staticmethod
    def refresh_result(video):
        if not video:
            return gr.update(value=None)
        manifest = pipeline.Manifest(pipeline.project_dir_for(video))
        candidates = [manifest.data.get('assembled')] + [s.get('dubbed_clip') or s.get('swapped_clip') for s in manifest.data['scenes']]
        path = next((p for p in candidates if p and Path(p).is_file()), None)
        final = bool(path) and path == manifest.data.get('assembled')
        return gr.update(value=path, label='Готовый фильм' if final else 'Черновик сцены' if path else 'Результат')

    @staticmethod
    def select_all(video):
        if not video:
            raise gr.Error("Сначала загрузите видео.")
        return scene_choices(pipeline.Manifest(pipeline.project_dir_for(video)))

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

    @contextmanager
    def _gpu(self, state, log):
        """Claim the GPU only while a Translation Studio process computes.

        Never hold it around a WanGP queue submission: the queue waits for this
        very claim, and the task would hang until somebody released it.
        """
        deadline = time.monotonic() + 30
        waiting = False
        while any_GPU_process_running(state, PlugIn_Id):
            pipeline.check_cancelled()
            if time.monotonic() > deadline:
                if self._gpu_busy_with_other_work():
                    raise RuntimeError("Видеокарта занята другой задачей WanGP. Дождитесь её завершения и повторите.")
                self._clear_gpu_status(state)
                break
            if not waiting:
                log('Жду, пока WanGP освободит видеокарту…')
                waiting = True
            time.sleep(0.5)
        acquire_GPU_ressources(state, PlugIn_Id, PlugIn_Name)
        try:
            yield
        finally:
            release_GPU_ressources(state, PlugIn_Id)

    def _run_threaded(self, work, tracker=None, finished=None):
        if not pipeline.WORK_LOCK.acquire(blocking=False):
            raise gr.Error("Translation Studio уже выполняет задачу. Дождитесь остановки или завершения.")
        pipeline.CANCEL.clear()
        logs, error = [], []

        log = TaskLog(logs, tracker)

        def target():
            try:
                work(log)
            except Exception as exc:
                traceback.print_exc()
                error.append(str(getattr(exc, 'message', exc)))

        thread = threading.Thread(target=copy_context().run, args=(target,), daemon=True)
        detached = False
        try:
            thread.start()
            while thread.is_alive():
                yield "\n".join(logs[-200:])
                time.sleep(0.5)
        except GeneratorExit:  # the page was closed or reloaded
            if tracker and thread.is_alive() and not pipeline.CANCEL.is_set() and tracker.independent():
                detached = tracker.detached = True
                record('page', 'left_task_continues', task=tracker.title)
                threading.Thread(target=self._finish_alone, args=(thread, error, tracker, finished), daemon=True).start()
            else:
                record('page', 'left_task_stopped', task=tracker.title if tracker else '')
            raise
        finally:
            if not detached:
                if thread.is_alive():
                    pipeline.CANCEL.set()
                    thread.join()
                    if tracker:
                        tracker.detached = True
                        tracker.finish_with('stopped', 'Страница была закрыта или обновлена. Готовое сохранено: повторный запуск продолжит с этого места.')
                pipeline.WORK_LOCK.release()
        text = "\n".join(logs[-400:])
        if pipeline.CANCEL.is_set():
            raise gr.Error("Готовое сохранено. Повторный запуск продолжит с этого места.")
        if error:
            raise gr.Error(error[0])
        yield text

    @staticmethod
    def _finish_alone(thread, error, tracker, finished):
        """Complete a task whose page is gone."""
        thread.join()
        try:
            if pipeline.CANCEL.is_set():
                tracker.finish_with('stopped', 'Готовое сохранено. Повторный запуск продолжит с этого места.')
            elif error:
                tracker.finish_with('error', error[0])
            else:
                pipeline.clean_temp(tracker.folder)
                tracker.finish_with('done', finished() if callable(finished) else finished or '')
            record('page', 'task_finished_alone', task=tracker.title, state=tracker.state)
        except Exception as exc:
            tracker.finish_with('error', str(exc))
        finally:
            pipeline.WORK_LOCK.release()

    def follow(self):
        """A page that opens during a task, or after it finished alone, shows that task."""
        tracker = self.tracker
        running = pipeline.WORK_LOCK.locked()
        if not tracker or not tracker.folder or not (running or tracker.detached):
            yield gr.update(), gr.update()
            return
        try:
            video = self.project_video(str(tracker.folder))
        except Exception as exc:
            record('page', 'follow_failed', error=str(exc))
            yield gr.update(), gr.update()
            return
        yield video, tracker.render() if running else gr.update()
        while pipeline.WORK_LOCK.locked() and self.tracker is tracker:
            time.sleep(1)
            yield gr.update(), tracker.render()
        time.sleep(1.5 if not running else 0)  # let the page finish loading the project first
        if self.tracker is tracker:
            tracker.detached = False
            yield gr.update(), tracker.render(next_steps_html(video))

    @staticmethod
    def _open(video):
        if not video:
            raise gr.Error("Сначала загрузите видео.")
        if pipeline.import_needed(video):
            raise gr.Error("Видео ещё готовится. Подождите: состояние видно под ним.")
        folder = pipeline.project_dir_for(video)
        return folder, pipeline.Manifest(folder)

    def _task(self, folder, title, stages, work, message="Готово.", select_all=False):
        """Run work in a thread and stream its log into the common outputs."""
        tracker = Tracker(title, stages)
        tracker.folder = folder
        self.tracker = tracker
        status = ''
        for status in self._run_threaded(work, tracker, message):
            yield gr.update(), gr.update(), status
        text = message() if callable(message) else message
        result = self._finish(folder, '\n'.join(filter(None, [status, text])), select_all)
        tracker.finish_with('done', text)
        yield result

    def _finish(self, folder, message="Готово.", select_all=False):
        manifest = pipeline.Manifest(folder)
        pipeline.clean_temp(folder)
        choices = scene_choices(manifest)
        return scene_rows(manifest), gr.update(choices=choices, **({'value': choices} if select_all else {})), message

    def run_prepare(self, video, state, whisper_model, threshold, review, speaker_count, translator_mode=DEFAULT_TRANSLATOR, redo_all=False):
        """Step 1: speech, scenes, voices and translation. Finished parts are never repeated."""
        folder, manifest = self._open(video)

        translator = TRANSLATORS.get(translator_mode, 'nllb')
        stages = plan_prepare(manifest, video, whisper_model, review, translator, bool(redo_all))

        def work(log):
            self._prepare(folder, video, state, log, whisper_model, threshold, review, speaker_count, translator_mode, redo_all)

        def message():
            rows = pipeline.editor_rows(pipeline.Manifest(folder))
            if not rows:
                return 'Речь в видео не найдена.'
            doubtful = sum(bool(row[5]) for row in rows)
            done = sum(bool(str(row[4]).strip()) for row in rows)
            voices = editor.summary(pipeline.Manifest(folder))
            return (f'Голосов в видео: {voices}. ' if voices else '') + f'Переведено реплик: {done}' + (f' из {len(rows)}.' if done < len(rows) else '.') + (f' Стоит проверить: {doubtful}.' if doubtful else '')
        yield from self._task(folder, 'Шаг 1', stages, work, message, select_all=not manifest.done('scenes'))

    def _prepare(self, folder, video, state, log, whisper_model, threshold, review, speaker_count, translator_mode, redo_all):
        manifest, translator = pipeline.Manifest(folder), TRANSLATORS.get(translator_mode, 'nllb')
        if not manifest.done('normalize'):
            log.stage('normalize')
        pipeline.stage_normalize(manifest, video, log)
        with self._gpu(state, log):
            if not manifest.done('transcribe'):
                log.stage('asr')
                run_worker('asr_worker.py', folder, log, extra=['--size', whisper_model])
                if review and whisper_model != 'large-v3':
                    log.stage('review')
                    try:
                        run_worker('asr_worker.py', folder, log, extra=['--review'])
                    except pipeline.TaskCancelled:
                        raise
                    except RuntimeError as exc:  # an improvement, not a requirement
                        log(f'Перепроверка речи пропущена: {exc}')
            current = pipeline.Manifest(folder)
            if not current.done('scenes'):
                log.stage('scenes')
            pipeline.stage_scenes(current, float(threshold), log)
            ids = [s['id'] for s in current.data['scenes'] if s.get('segments')]
            if not ids:
                log('Речь не найдена.')
                log.skip('background')
                log.skip('voices')
                log.skip('translate')
                return
            redo = bool(redo_all) and any(any(s.get('ru') or []) for s in current.data['scenes'])
            waiting = lambda: sum(len(s.get('segments', [])) if redo else pipeline.untranslated(s) for s in current.data['scenes'])
            log.resize('translate', waiting())
            # Speakers come first: lines shared by two people can still be split before the translation.
            if not current.done('original_voices') and not any(any(s.get('ru', [])) for s in current.data['scenes']):
                self._background(current, state, log, claimed=True)
                log.stage('voices')
                try:
                    pipeline.stage_original_voices(current, log, voice_count(speaker_count))
                except pipeline.TaskCancelled:
                    raise
                except RuntimeError as exc:
                    log(f'Голоса пока не определены: {exc}')
            else:
                log.skip('background')
            missing = waiting()
            if missing:
                log.stage('translate', units=missing)
            log(f'Перевожу: {translator_mode}.')
            run_worker('translation_worker.py', folder, log, extra=['--model', translator, '--scenes', ','.join(map(str, ids)), *(['--redo', 'all'] if redo else [])])

    def _background(self, manifest, state, log, claimed=False):
        """Separate voices from music and noises once per film. Without it the film is still made, with a quieter original under the lines."""
        if not manifest.data['probe'].get('has_audio', True) or soundtrack.background_ready(manifest):
            return
        log.stage('background', units=background_seconds(manifest))
        try:
            with nullcontext() if claimed else self._gpu(state, log):
                pipeline.stage_background(manifest, log)
        except pipeline.TaskCancelled:
            raise
        except RuntimeError as exc:
            pipeline.check_cancelled()
            record('background', 'error', error=str(exc))
            log(f'Не удалось отделить голоса от фона: {exc}')

    @staticmethod
    def _last_edits(manifest, edits):
        """A change made in the table just before the click."""
        try:
            editor.apply(manifest, edits)
        except (ValueError, KeyError, StopIteration, IndexError, TypeError) as exc:
            raise gr.Error(str(exc) if isinstance(exc, ValueError) else 'Последняя правка в таблице не сохранилась. Повторите её.')

    @staticmethod
    def _title(manifest, video):
        return Path(manifest.data.get('source') or video).stem

    def run_dub(self, video, selected, edits, state, speaker_count=COUNT_VOICES, lipsync=False, engine=LIPSYNC_ENGINES[0],
                face='Основное лицо', resolution=list(pipeline.VIDEO_RESOLUTIONS)[1], lipsync_steps=12, original_voice=''):
        """Step 2: speech, optional lip sync and the film. Only changed lines are spoken again."""
        folder, manifest = self._open(video)
        self._last_edits(manifest, edits)
        chosen = parse_choices(selected)
        ids = [s['id'] for s in manifest.data['scenes'] if any(str(x).strip() for x in s.get('ru', [])) and (not chosen or s['id'] in chosen)]
        if not ids:
            raise gr.Error("Нет перевода для озвучки. Сначала выполните шаг 1 или заполните перевод в таблице.")
        self._keep(manifest, original_voice)

        stages = plan_dub(manifest, ids, bool(lipsync), engine)

        def work(log):
            self._dub(folder, state, log, ids, speaker_count, lipsync, engine, face, resolution, lipsync_steps)

        yield from self._task(folder, 'Шаг 2', stages, work, lambda: self._film_words(folder))

    @staticmethod
    def _film_words(folder):
        current = pipeline.Manifest(folder)
        rushed = sum('Слишком длинно' in row[5] for row in pipeline.editor_rows(current))
        return f"Готовый фильм: {current.data['assembled']}" + (f'\nРеплик, которые звучат слишком быстро: {rushed}.' if rushed else '') + voice_warning(current)

    def _dub(self, folder, state, log, ids, speaker_count, lipsync, engine, face, resolution, lipsync_steps):
        current = pipeline.Manifest(folder)
        plan = {s.kind: s for s in plan_dub(current, ids, bool(lipsync), engine)}
        self._background(current, state, log)
        if needs_voices(current, ids):
            log.stage('voices')
            with self._gpu(state, log):
                pipeline.stage_original_voices(current, log, voice_count(speaker_count))
        if plan['tts'].state != 'cached':
            log.stage('tts', units=plan['tts'].units, parts=plan['tts'].parts)
            with self._gpu(state, log):
                pipeline.stage_voice(current, ids, log)
        else:
            log.skip('tts')
            pipeline.stage_voice(current, ids, log)
        if lipsync:
            fast = engine.startswith('MuseTalk')
            synced = plan['lipsync' if fast else 'infinitetalk']
            if synced.state != 'cached':
                log.stage(synced.kind, units=synced.units, parts=synced.parts)
            else:
                log.skip(synced.kind)
            if fast:
                with self._gpu(state, log):
                    pipeline.stage_fast_lipsync(current, ids, log, FACE_CHOICES[face])
            else:
                pipeline.stage_lipsync(current, self.api_session, ids, resolution, int(lipsync_steps), log)
        log.stage('assemble', units=plan['assemble'].units, variant=plan['assemble'].variant)
        pipeline.stage_assemble(current, log, use_lipsync=bool(lipsync))

    def run_all(self, video, edits, state, whisper_model, threshold, review_asr, speaker_count, translator_mode=DEFAULT_TRANSLATOR, redo_all=False, consent=False,
                lipsync=False, engine=LIPSYNC_ENGINES[0], face='Основное лицо', resolution=list(pipeline.VIDEO_RESOLUTIONS)[1], lipsync_steps=12, original_voice=''):
        """From a video to a dubbed film without stops. What is ready is not repeated, what the user has written is not changed."""
        folder, manifest = self._open(video)
        if manifest.done('scenes'):
            self._last_edits(manifest, edits)
        asked = bool(consent) and bool(review.load_key())
        stages = plan_all(manifest, video, whisper_model, review_asr, TRANSLATORS.get(translator_mode, 'nllb'), bool(redo_all), bool(lipsync), engine, asked)
        notes = []

        def work(log):
            self._prepare(folder, video, state, log, whisper_model, threshold, review_asr, speaker_count, translator_mode, redo_all)
            current = pipeline.Manifest(folder)
            if not translated(current):
                notes.append('Речь в видео не найдена, поэтому фильм не собран.')
                for kind in ('advice', 'tts', 'lipsync', 'infinitetalk', 'assemble'):
                    log.skip(kind)
                return
            self._keep(current, original_voice)
            unseen = len(review.unchecked(current))
            if asked and unseen:
                log.stage('advice', units=unseen)
                try:
                    run_worker('review_worker.py', folder, log, extra=['--title', self._title(current, video), '--fresh'], timeout=1500)
                except pipeline.TaskCancelled:
                    raise
                except RuntimeError as exc:  # the film is more important than the check
                    pipeline.check_cancelled()
                    notes.append(f'Проверка DeepSeek не удалась: {exc}')
                    log(notes[-1])
            else:
                log.skip('advice')
            current = pipeline.Manifest(folder)
            if count := review.take_best(current):
                notes.append(f'DeepSeek улучшил реплик: {count}. Прежний перевод виден под ними, его можно вернуть.')
                log(notes[-1])
            if not asked:
                notes.append('Перевод не проверялся в DeepSeek: нет ключа или согласия в разделе «Проверка перевода».')
            self._dub(folder, state, log, translated(current), speaker_count, lipsync, engine, face, resolution, lipsync_steps)

        def message():
            ready = pipeline.Manifest(folder).data.get('assembled')
            return '\n'.join([*([self._film_words(folder)] if ready else []), *notes])
        yield from self._task(folder, 'Весь фильм', stages, work, message, select_all=True)

    def run_find_voices(self, video, count, state):
        folder, manifest = self._open(video)
        if not manifest.done('scenes'):
            raise gr.Error('Сначала выполните шаг 1.')

        def work(log):
            log.stage('voices')
            with self._gpu(state, log):
                pipeline.stage_original_voices(manifest, log, voice_count(count), again=True)
        yield from self._task(folder, 'Голоса', [Stage('voices', float(manifest.data['probe']['duration']))], work,
                              lambda: f'Голосов в видео: {editor.summary(pipeline.Manifest(folder))}. Просмотрите персонажей над таблицей и поправьте, где нужно.')

    @staticmethod
    def key_state():
        return 'Ключ сохранён. Новый заменит его, пустое поле удалит.' if review.load_key() else 'Создаётся на platform.deepseek.com. Хранится в диспетчере учётных данных Windows, не в настройках WanGP.'

    @staticmethod
    def keep_consent(value):
        try:
            review.save_consent(value)
        except OSError as exc:
            record('review_consent', 'error', error=str(exc))
            gr.Warning('Не удалось запомнить согласие. Оно действует до закрытия страницы.')

    def save_review_key(self, value):
        try:
            gr.Info(review.save_key(value))
        except review.ReviewError as exc:
            gr.Warning(str(exc))
        return gr.update(value='', info=self.key_state())

    def run_review(self, video, keys, consent):
        folder, manifest = self._open(video)
        lines = [line for line in review.lines_of(manifest) if line['ru']]
        if not lines:
            raise gr.Error('Перевода ещё нет. Сначала выполните шаг 1.')
        if not review.load_key():
            raise gr.Error('Введите ключ DeepSeek в разделе «Проверка перевода» под таблицей.')
        if not consent:
            raise gr.Error('Разрешите отправлять текст в DeepSeek: галочка в разделе «Проверка перевода» под таблицей.')
        keys = [key for key in str(keys or '').split(',') if key]

        def work(log):
            log.stage('advice')
            run_worker('review_worker.py', folder, log, extra=['--title', self._title(manifest, video), '--keys', ','.join(keys)], timeout=1500)
        yield from self._task(folder, 'Проверка перевода', [Stage('advice', len(keys) or len(lines))], work, lambda: review.summary(pipeline.Manifest(folder)))

    def run_preview_lipsync(self, video, state, face):
        folder, manifest = self._open(video)
        scene = next((s for s in manifest.data['scenes'] if s.get('dub_audio')), None)
        if not scene:
            raise gr.Error('Сначала выполните шаг 2: для пробы нужна озвучка.')

        def work(log):
            log.stage('preview')
            with self._gpu(state, log):
                run_worker('fast_worker.py', folder, log, extra=['--face', FACE_CHOICES[face], '--scenes', str(scene['id']), '--benchmark-seconds', '7'])
        for values in self._task(folder, 'Проба губ', [Stage('preview', 7)], work, 'Проба готова. Если лицо и губы в порядке, включите «Синхронизировать губы» и повторите шаг 2.'):
            yield (*values, gr.update())
        import json
        path = json.loads((folder/'musetalk_benchmark.json').read_text(encoding='utf-8'))['output']
        yield (*values, gr.update(value=path, visible=True))

    def run_analyze(self, video, state):
        folder, manifest = self._open(video)
        if not manifest.done("scenes"):
            raise gr.Error("Сначала выполните шаг 1.")
        if manifest.done("people"):
            yield self._finish(folder, "Люди уже описаны: смотрите таблицу сцен и кадры.")
            return

        def work(log):
            log.stage('people')
            with self._gpu(state, log):
                pipeline.run_people_worker(folder, log)
        yield from self._task(folder, 'Люди в кадре', [Stage('people', sum(not s.get('people_done') for s in manifest.data['scenes']))], work, 'Описания людей добавлены в таблицу сцен.')

    def run_frames(self, video, selected, character, swap_steps, swap_model):
        """Assign the photo to the selected scenes and create their new frames; finished frames of the same photo are kept."""
        folder, manifest = self._open(video)
        if not manifest.done('scenes'):
            raise gr.Error("Сначала выполните шаг 1: видео нужно разбить на сцены.")
        ids = parse_choices(selected)
        if not ids:
            raise gr.Error("Выберите сцены в разделе «Сцены и обрезка».")
        scenes = [s for s in manifest.data['scenes'] if s['id'] in ids]
        image = pipeline.store_asset(manifest, character) if character else None
        if not image and any(not s.get('replace_image') for s in scenes):
            raise gr.Error("Загрузите фото персонажа.")
        model = SWAP_MODEL_LABELS[swap_model]
        for scene in scenes:
            photo = image or scene['replace_image']
            if scene.get('replace_image') != photo or scene.get('swap_model') != model:
                scene.update(replace_image=photo, swap_model=model)
                for key in ('swap_frame','windows','swapped_clip','dubbed_clip'):
                    scene.pop(key, None)
        manifest.save()
        record('photo','assigned',project=str(folder),scenes=ids,path=image,model=swap_model)

        def work(log):
            log.stage('frames')
            pipeline.stage_swap_frames(manifest, self.api_session, ids, log, int(swap_steps))
        parts = {s['id']: len(pipeline.windows_for(s, manifest.data['probe']['fps'])) for s in scenes}
        yield from self._task(folder, 'Новый персонаж', [Stage('frames', sum(parts.values()), f'{model}:{int(swap_steps)}', parts)], work,
                              'Кадры готовы. Проверьте их и нажмите «Перенести движение».')

    def run_viggle(self, video, selected, resolution):
        folder, manifest = self._open(video)
        chosen = parse_choices(selected)
        ids = [s["id"] for s in manifest.data["scenes"] if s.get("swap_frame") and (not chosen or s['id'] in chosen)]
        if not ids:
            raise gr.Error("Сначала создайте кадры с персонажем.")

        def work(log):
            log.stage('motion')
            pipeline.stage_viggle(manifest, self.api_session, ids, resolution, log)
        parts = {s['id']: len(pipeline.windows_for(s, manifest.data['probe']['fps'])) for s in manifest.data['scenes'] if s['id'] in ids}
        yield from self._task(folder, 'Движение', [Stage('motion', sum(parts.values()), resolution, parts)], work,
                              'Движение перенесено. Соберите видео или повторите шаг 2 для озвучки.')

    def run_assign_voice(self, video, selected, voice):
        folder, manifest = self._open(video)
        ids = parse_choices(selected)
        if not ids:
            raise gr.Error("Выберите сцены.")
        voice = pipeline.store_asset(manifest, voice) if voice else None
        for scene in manifest.data["scenes"]:
            if scene["id"] in ids:
                scene["voice_sample"] = voice
                scene.pop("dub_audio", None)
                scene.pop("dubbed_clip", None)
                scene.pop('lipsync_windows',None)
                for segment in scene.get('segments',[]):segment.pop('voice_override',None)
        manifest.save()
        record('voice_sample','assigned',project=str(folder),scenes=ids,path=voice)
        return f"{'Голос из образца' if voice else 'Оригинальные голоса из видео'} назначены сценам: {', '.join(f'S{i:02d}' for i in ids)}.", scene_rows(manifest)

    @staticmethod
    def _keep(manifest, choice):
        """Remember what stays of the original voice."""
        kind = next((k for k, title in soundtrack.KEEP.items() if title == choice), None)
        if kind and kind != manifest.data.get('original_voice', 'sounds'):
            manifest.data['original_voice'] = kind
            manifest.save()

    def run_assemble(self, video, original_voice=''):
        folder, manifest = self._open(video)
        if not any(s.get("swapped_clip") or s.get("dub_audio") for s in manifest.data["scenes"]):
            raise gr.Error("Собирать пока нечего: озвучьте видео или замените персонажа.")
        self._keep(manifest, original_voice)

        def work(log):
            log.stage('assemble')
            pipeline.stage_assemble(manifest, log)
        yield from self._task(folder, 'Сборка', [assemble_stage(manifest, any(s.get('dubbed_clip') for s in manifest.data['scenes']))], work,
                              lambda: f"Готовый фильм: {pipeline.Manifest(folder).data['assembled']}" + voice_warning(pipeline.Manifest(folder)))

    def run_cancel(self, video=None):
        record('cancel','requested')
        running = pipeline.cancel_current()
        if running and self.tracker:
            self.tracker.stopping()
            return self.tracker.render()
        return self.idle_panel(video, 'Сейчас ничего не выполняется.')

    def run_reset_gpu(self, state):
        if pipeline.WORK_LOCK.locked():
            return 'Translation Studio выполняет задачу. Сначала нажмите «Остановить».'
        self._clear_gpu_status(state)
        return "Видеокарта освобождена." if not self._gpu_busy_with_other_work() else \
            "Блокировка снята, но память видеокарты ещё занимает другой процесс."

    def run_clean_all(self):
        if pipeline.WORK_LOCK.locked():
            return 'Идёт задача: временные файлы сейчас нужны.'
        count, freed = pipeline.clean_all_projects()
        return f"Удалено временных файлов: {count}, освобождено {freed / 1048576:.1f} МБ."
