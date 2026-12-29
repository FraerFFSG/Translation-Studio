"""What a running task is doing, how far it is and when it will end.

Pure Python: the plugin feeds stage changes and the pipeline's log lines, and shows the HTML of render().
"""
import json
import math
import os
import re
import statistics
import threading
import time
from html import escape

from .diagnostics import LOG_PATH, record

TIMING_PATH = LOG_PATH.with_name('timing.json')
_timing_lock = threading.Lock()

# title, what happens now, unit, seconds to start, seconds per unit, measured on an RTX 3060.
# rough: never measured, the estimate is only trusted after the first real run.
KINDS = {
    'normalize': ('Подготовка видео', 'Готовлю рабочую копию и звук', 'time', .5, .042, False),
    'asr': ('Распознавание речи', 'Перевожу речь в текст', 'time', 14, .043, False),
    'review': ('Перепроверка неразборчивых мест', 'Слушаю сомнительные места ещё раз', 'time', 4, .03, False),
    'scenes': ('Поиск смены сцен', 'Ищу границы сцен', 'time', .5, .005, False),
    'background': ('Отделение голосов от фона', 'Отделяю речь от музыки и шумов: они останутся в фильме', 'time', 18, .27, False),
    'voices': ('Определение голосов', 'Разделяю говорящих и беру образцы голосов', 'time', 13, .1, False),
    'translate': ('Перевод', 'Перевожу реплики на русский', 'реплик', 14, .2, False),
    'advice': ('Проверка перевода', 'DeepSeek читает перевод и предлагает варианты', 'реплик', 25, .35, True),
    'tts': ('Озвучка реплик', 'Записываю русскую речь', 'реплик', 110, 3.1, False),
    'lipsync': ('Синхронизация губ', 'Подгоняю губы под русскую речь', 'кадров', 25, 2.3, False),
    'infinitetalk': ('Синхронизация губ · InfiniteTalk', 'Создаю кадры с новой мимикой', 'фрагментов', 60, 180, True),
    'assemble': ('Сборка фильма', 'Свожу звук и записываю видео', 'time', 6, .08, False),
    'people': ('Описание людей', 'Рассматриваю кадры сцен', 'сцен', 17, 31, False),
    'frames': ('Кадры с новым персонажем', 'Рисую персонажа в кадрах сцен', 'кадров', 40, 90, True),
    'motion': ('Перенос движения', 'Оживляю кадры движением из видео', 'фрагментов', 60, 240, True),
    'preview': ('Проба синхронизации губ', 'Готовлю 7 секунд для проверки', 'кадров', 25, 2.3, False),
}


# Variants whose speed is nothing like the default one: (start, seconds per unit).
VARIANT_SPEED = {('translate', 'uncensored'): (32, .93), ('assemble', 'copy'): (4, .035), ('assemble', 'gpu-film'): (5, .045), ('assemble', 'gpu-film-hd'): (6, .057),
                 ('assemble', 'gpu-parts'): (8, .08), ('assemble', 'gpu-parts-hd'): (8, .13), ('assemble', 'film-hd'): (6, .18), ('assemble', 'parts-hd'): (6, .3)}


def _base(kind, units, variant):
    start, rate = VARIANT_SPEED.get((kind, variant), KINDS[kind][3:5])
    return start + rate * max(0, units)


# These stages run in WanGP's own queue, which lives only while the page is open.
QUEUE_KINDS = {'infinitetalk', 'frames', 'motion'}


def clock(seconds):
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    return f'{hours}:{rest//60:02d}:{rest%60:02d}' if hours else f'{rest//60}:{rest%60:02d}'


def duration(seconds, rounded=False):
    """Readable duration. An estimate is rounded: false precision only makes it jump."""
    seconds = max(1, round(seconds))
    if rounded:
        step = 1 if seconds < 10 else 5 if seconds < 120 else 10 if seconds < 600 else 60
        seconds = max(1, round(seconds/step)*step)
    if seconds < 60:
        return f'{seconds} с'
    if seconds < 3600:
        return f'{seconds//60} мин' + (f' {seconds%60:02d} с' if seconds % 60 else '')
    return f'{seconds//3600} ч {seconds%3600//60:02d} мин'


def of_total(done, total, unit):
    """«3 из 13 реплик», but «0 из 1 реплики»."""
    if int(total) % 10 == 1 and int(total) % 100 != 11:
        unit = {'реплик': 'реплики', 'кадров': 'кадра', 'сцен': 'сцены', 'фрагментов': 'фрагмента'}.get(unit, unit)
    return f'{done} из {total} {unit}'


def _history():
    try:
        return json.loads(TIMING_PATH.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def predict(kind, units, variant='', history=None):
    """Seconds for a stage, and whether this computer has already shown how fast it is."""
    rough = KINDS[kind][5]
    base = _base(kind, units, variant)
    ratios = (_history() if history is None else history).get(f'{kind}:{variant}', [])
    return base * (statistics.median(ratios) if ratios else 1), bool(ratios) or not rough


def remember(kind, units, variant, seconds):
    ratio = seconds / _base(kind, units, variant)
    if not .02 < ratio < 50:
        return
    with _timing_lock:
        history = _history()
        history[f'{kind}:{variant}'] = [*history.get(f'{kind}:{variant}', [])[-4:], round(ratio, 3)]
        try:
            TIMING_PATH.parent.mkdir(parents=True, exist_ok=True)
            temporary = TIMING_PATH.with_suffix('.tmp')
            temporary.write_text(json.dumps(history, ensure_ascii=False, indent=1), encoding='utf-8')
            os.replace(temporary, TIMING_PATH)
        except OSError as exc:
            record('timing', 'save_failed', error=str(exc))


class Stage:
    def __init__(self, kind, units=0, variant='', parts=None, cached=False, title=None):
        self.kind, self.units, self.variant, self.parts = kind, units, variant, dict(parts or {})
        self.title, self.doing, self.unit = KINDS[kind][:3]
        self.title = title or self.title
        self.state = 'cached' if cached else 'todo'
        self.started = self.ended = None
        self.fraction, self.base, self.first, self.moved = 0., None, None, None
        self.scene_progress, self.scene = {}, None
        self.count = ''
        self.extra_until = None
        self.reason = 'уже готово'
        self.measurable = True  # False: a download or reused parts would spoil the statistics

    def predicted(self):
        return predict(self.kind, self.units, self.variant)

    def set_progress(self, done, total, now, scene=None):
        if total <= 0:
            return
        share = min(1., max(0., done/total))
        if scene is not None and scene in self.parts:
            self.scene = scene
            self.scene_progress[scene] = share
            weight = sum(self.parts.values()) or 1
            share = sum(self.parts[i]*v for i, v in self.scene_progress.items())/weight
        if self.base is None:
            self.base = share  # what an earlier run had already finished
        # Loading the model precedes the first result: the speed is measured from that result on.
        if self.first is None and share > self.base:
            self.first = (now, share)
        if share > self.fraction or self.moved is None:
            self.fraction, self.moved = max(share, self.fraction), now

    def remaining(self, now):
        if self.state in ('done', 'cached'):
            return 0.
        expected, known = self.predicted()
        if self.state == 'todo':
            return expected
        extra = max(0., (self.extra_until or 0) - now)
        return max(1., extra + self._remaining(now, expected, known))

    def _remaining(self, now, expected, known):
        elapsed = now - self.started
        if self.fraction >= 1:
            return 0.
        # Past the estimate the end is still ahead, just closer and closer.
        prior = max(expected - elapsed, .1*expected*min(1., .9*expected/max(elapsed, .01)))
        if self.first is None:
            return prior
        gained = self.fraction - self.first[1]
        if gained > 0 and self.moved > self.first[0]:
            speed = gained/(self.moved - self.first[0])
        elif not known and self.moved > self.started:  # nothing better is known about this operation
            gained = self.fraction - self.base
            speed = gained/(self.moved - self.started)
        else:
            return prior
        measured = max(0., (1-self.fraction)/speed - (now-self.moved))
        trust = min(1., gained/.25)
        return trust*measured + (1-trust)*prior


class Tracker:
    """State of one task. Written by the worker thread, read by the page."""

    def __init__(self, title, stages):
        self.title = title
        self.stages = list(stages)
        self.lock = threading.RLock()
        self.started = time.monotonic()
        self.heard = self.started
        self.state = 'running'
        self.result = self.note = ''
        self.ended = self.finish = self.seen = None
        self.percent = 0
        self.folder = None
        self.detached = False  # the page was closed or reloaded, the task went on

    # --- written by the task
    @property
    def current(self):
        return next((s for s in self.stages if s.state == 'active'), None)

    def stage(self, kind, units=None, parts=None, variant=None):
        with self.lock:
            now = time.monotonic()
            self._close(now)
            stage = next((s for s in self.stages if s.kind == kind and s.state in ('todo', 'cached')), None)
            if stage is None:
                stage = Stage(kind)
                position = next((i for i, s in enumerate(self.stages) if s.state == 'todo'), len(self.stages))
                self.stages.insert(position, stage)
            for name, value in (('units', units), ('parts', parts), ('variant', variant)):
                if value is not None:
                    setattr(stage, name, value)
            stage.state, stage.started = 'active', now
            self.note, self.heard = '', now
            record('stage', 'start', stage=kind, units=stage.units, expected=round(stage.predicted()[0], 1))

    def skip(self, kind):
        """The stage turned out to be unnecessary."""
        with self.lock:
            for stage in self.stages:
                if stage.kind == kind and stage.state in ('todo', 'active'):
                    stage.state, stage.reason = 'cached', 'не понадобилось'

    def resize(self, kind, units):
        """The real amount of work became known, for example the number of lines."""
        with self.lock:
            for stage in self.stages:
                if stage.kind == kind and stage.state == 'todo':
                    stage.units = units

    def _close(self, now, state='done'):
        stage = self.current
        if stage is None:
            return
        stage.state, stage.ended = state, now
        if state == 'done':
            seconds = now - stage.started
            record('stage', 'done', stage=stage.kind, seconds=round(seconds, 1), expected=round(stage.predicted()[0], 1))
            # One or two repeated lines say nothing about a whole film.
            if stage.measurable and stage.units >= (5 if stage.kind in ('tts', 'translate') else 1):
                remember(stage.kind, stage.units, stage.variant, seconds)

    def finish_with(self, state, result=''):
        with self.lock:
            if self.state in ('done', 'error', 'stopped'):
                return
            now = time.monotonic()
            self._close(now, {'done': 'done', 'error': 'failed', 'stopped': 'stopped'}[state])
            self.state, self.result, self.ended = state, result, now

    def independent(self):
        """True when the rest of the task no longer needs the open page."""
        with self.lock:
            return self.state == 'running' and not any(s.kind in QUEUE_KINDS and s.state in ('todo', 'active') for s in self.stages)

    def stopping(self):
        with self.lock:
            if self.state == 'running':
                self.state = 'stopping'

    def message(self, text):
        """Understand a pipeline log line. Unknown lines only prove that the task is alive."""
        with self.lock:
            now = time.monotonic()
            self.heard = now
            stage = self.current
            if stage is None:
                return
            self._notice(stage, text, now)
            if stage.kind == 'tts' and (m := re.search(r'(\d+) реплик не помещаются', text)):
                rate = predict('tts', 1, stage.variant)[0] - predict('tts', 0, stage.variant)[0]
                stage.extra_until = now + 1.5 + int(m[1])*max(rate, 1.)
                self.note = f'{m[1]} длинных реплик записываю заново в быстром темпе'
                return
            if stage.kind == 'review' and 'Сомнительных реплик нет' in text:
                self.skip('review')
                return
            scene = re.search(r'(?:\bS0*|сцен[аы] )(\d+)', text)
            scene = int(scene[1]) if scene else None
            if m := re.search(r'(?:Речь|Фон|Сборка): ([\d.]+)/([\d.]+) с', text):
                stage.set_progress(float(m[1]), float(m[2]), now)
                stage.count = f'{clock(float(m[1]))} из {clock(float(m[2]))}'
            elif m := re.search(r'Уточнение речи (\d+)/(\d+)', text):
                stage.set_progress(int(m[1])-1, int(m[2]), now)
                stage.count = f'место {m[1]} из {m[2]}'
            elif m := re.search(r'(?:готово|синтезирую) (\d+)/(\d+)', text):
                stage.set_progress(int(m[1]), int(m[2]), now, scene)
                stage.count = of_total(m[1], m[2], stage.unit)
            elif m := re.search(r'окн[оа] (\d+)/(\d+)', text):
                finished = 'уже готов' in text
                stage.window = (int(m[1]), int(m[2]))
                stage.set_progress(int(m[1])-(not finished), int(m[2]), now, scene)
                stage.count = of_total(m[1], m[2], 'фрагментов')
            elif (m := re.search(r'окно (\d+).*?(\d+)%\s*$', text)) and getattr(stage, 'window', None):
                index, total = stage.window
                stage.set_progress(index-1+min(99, int(m[2]))/100, total, now, scene)
            if len(stage.parts) > 1 and stage.scene in stage.parts:
                position = list(stage.parts).index(stage.scene)+1
                prefix = f'сцена {position} из {len(stage.parts)}'
                if stage.count and not stage.count.startswith('сцена'):
                    stage.count = f'{prefix} · {stage.count}'

    def _notice(self, stage, text, now):
        if re.search(r'^Загрузка |Веса загружены|Проверяю веса|Конвертирую|Downloading', text):
            stage.measurable = False
            self.note = 'Скачиваю модель. Это нужно только один раз'
        elif stage.kind not in ('tts', 'translate') and re.search(r'уже готов|сохранён, пропускаю', text):
            stage.measurable = False
        elif 'Жду, пока WanGP' in text or 'Queued in WanGP' in text:
            self.note = 'Жду своей очереди: видеокарту занимает WanGP'
        elif re.search(r'[Зз]агружаю|Loading', text):
            self.note = 'Загружаю модель в видеокарту'
        elif re.search(r'повторю по одной|продолжаю только незавершённые|осталось трудных реплик', text):
            self.note = 'Часть ответа не подошла, повторяю её'
        else:
            self.note = ''

    # --- read by the page
    def snapshot(self):
        with self.lock:
            now = self.ended or time.monotonic()
            elapsed = now - self.started
            left = sum(s.remaining(now) for s in self.stages) if self.state in ('running', 'stopping') else 0.
            if self.state == 'running':
                target = now + left
                if self.finish is None:
                    self.finish = target
                else:  # smooth: a wandering finish time is worse than a slightly late one
                    self.finish += (target-self.finish)*(1-math.exp(-(now-self.seen)/6))
                self.seen = now
                left = max(1., self.finish-now)
                share = 100*elapsed/max(.1, elapsed+left)
                self.percent = min(99, max(self.percent, int(share)))
            elif self.state == 'done':
                self.percent = 100
            sure = all(s.predicted()[1] or s.fraction > .1 for s in self.stages if s.state in ('todo', 'active'))
            return dict(percent=self.percent, elapsed=elapsed, left=left, sure=sure, silent=now-self.heard)

    def caption(self):
        """Short text for the button."""
        if self.state == 'stopping':
            return '⏳ Останавливаю…'
        view = self.snapshot()
        return f"⏳ {view['percent']}% · осталось ≈ {duration(view['left'], True)}"

    def render(self, extra=''):
        with self.lock:
            view = self.snapshot()
            stage = self.current
            left = duration(view['left'], True)
            if self.state == 'running':
                end = time.strftime('%H:%M', time.localtime(time.time()+view['left']))
                facts = [('Прошло', clock(view['elapsed'])), ('Осталось', f'≈ {left}'), ('Закончится', f'около {end}')]
                headline = (stage.doing if stage else 'Запускаю') + '…'
                kind = 'run'
            else:
                facts = [('Прошло' if self.state == 'stopping' else 'Заняло', clock(view['elapsed']))]
                headline = {'stopping': 'Останавливаю: заканчиваю текущую операцию…', 'done': 'Готово', 'error': 'Не получилось', 'stopped': 'Остановлено'}[self.state]
                kind = {'stopping': 'stop', 'done': 'ok', 'error': 'bad', 'stopped': 'stop'}[self.state]
            hints = []
            if self.state == 'running':
                if not self.independent():
                    hints.append('Не закрывайте и не обновляйте страницу до конца озвучки: иначе задача остановится, а готовое сохранится.')
                if self.note:
                    hints.append(self.note+'.')
                if not view['sure']:
                    hints.append('Время приблизительное: на этом компьютере такая операция ещё не измерялась.')
                expected = stage.predicted()[0] if stage else 0
                if view['silent'] > max(120, 1.5*expected):
                    hints.append(f"Нет новостей {duration(view['silent'], True)}. Если так продолжится, нажмите «Остановить» и повторите шаг: готовое сохранится.")
            if self.state == 'done':  # the options matter now, the stages shrink to one line
                spent = [f'{s.title} {clock(s.ended-s.started)}' for s in self.stages if s.state == 'done' and s.ended-s.started >= 1]
                facts.extend(('', item) for item in spent if len(spent) > 1)
                rows = ''
            else:
                rows = ''.join(self._row(s) for s in self.stages)
            return panel(f'{self.title} · {headline}', kind, view['percent'], facts, rows, self.result, hints, extra)

    def _row(self, stage):
        now = self.ended or time.monotonic()
        icon = {'todo': '○', 'active': '▶', 'done': '✓', 'cached': '✓', 'failed': '✕', 'stopped': '■'}[stage.state]
        bar = ''
        if stage.state == 'cached':
            side = stage.reason
        elif stage.state == 'todo':
            side = f'≈ {duration(stage.predicted()[0], True)}' if self.state == 'running' else '' if self.state == 'stopping' else 'не выполнено'
        elif stage.state == 'active':
            side = f'ещё ≈ {duration(stage.remaining(now), True)}' if self.state == 'running' else 'останавливаю'
            width = 100*stage.fraction if stage.fraction else None
            style = f" style='width:{width:.0f}%'" if width is not None else ''
            bar = f"<div class='ss-mini{'' if width is not None else ' wait'}'><i{style}></i></div>"
        else:
            side = clock(stage.ended-stage.started) + {'failed': ' · ошибка', 'stopped': ' · прервано'}.get(stage.state, '')
        count = f"<small>{escape(stage.count)}</small>" if stage.count and stage.state in ('active', 'failed', 'stopped') else ''
        return f"<li class='{stage.state}'><span class='ss-icon'>{icon}</span><span class='ss-name'>{escape(stage.title)}{count}{bar}</span><span class='ss-side'>{escape(side)}</span></li>"


def panel(title, kind='', percent=None, facts=(), stages='', text='', hints=(), extra=''):
    html = [f"<div class='ss-panel {kind}'><div class='ss-head'><b>{escape(title)}</b>"]
    if percent is not None and kind == 'run':
        html.append(f"<span class='ss-percent'>{percent}%</span>")
    html.append('</div>')
    if percent is not None and kind in ('run', 'stop'):
        html.append(f"<div class='ss-bar' role='progressbar' aria-valuemin='0' aria-valuemax='100' aria-valuenow='{percent}'><i style='width:{percent}%'></i></div>")
    if facts:
        html.append("<div class='ss-facts'>" + ''.join(f'<span>{escape(k)} <b>{escape(v)}</b></span>' if k else f'<small>{escape(v)}</small>' for k, v in facts) + '</div>')
    if text:
        html.append("<p class='ss-text'>" + escape(text).replace('\n', '<br>') + '</p>')
    html.extend(f"<p class='ss-hint'>{escape(h)}</p>" for h in hints)
    if stages:
        html.append(f"<ol class='ss-stages'>{stages}</ol>")
    return ''.join(html) + extra + '</div>'


def options(items):
    """What can be done next. items: (action, explanation, seconds or None, recommended)."""
    rows = []
    for action, why, seconds, best in items:
        badge = "<em>Рекомендуется</em>" if best else ''
        cost = f"<span class='ss-side'>≈ {duration(seconds, True)}</span>" if seconds else ''
        rows.append(f"<li class='{'best' if best else ''}'><span class='ss-name'><b>{escape(action)}</b>{badge}<small>{escape(why)}</small></span>{cost}</li>")
    return "<div class='ss-next'><h4>Что дальше</h4><ul>" + ''.join(rows) + '</ul></div>' if rows else ''


CSS = """
.ss-panel { padding:14px 16px; border:1px solid var(--border-color-primary,#444); border-left:4px solid var(--color-accent,#4a9eff); border-radius:8px; background:var(--block-background-fill,#1b1f27); color:var(--body-text-color); }
.ss-panel.ok { border-left-color:#4caf50; } .ss-panel.bad { border-left-color:#e5534b; } .ss-panel.stop { border-left-color:#d9a23b; }
.ss-panel .ss-head { display:flex; justify-content:space-between; gap:12px; align-items:baseline; font-size:1.12em; }
.ss-panel .ss-percent { font-size:1.35em; font-weight:700; font-variant-numeric:tabular-nums; }
.ss-panel .ss-bar { height:10px; margin:8px 0; border-radius:5px; background:var(--border-color-primary,#444); overflow:hidden; }
.ss-panel .ss-bar i { display:block; height:100%; background:var(--color-accent,#4a9eff); transition:width .6s linear; }
.ss-panel .ss-facts { display:flex; flex-wrap:wrap; gap:4px 28px; font-variant-numeric:tabular-nums; }
.ss-panel p { margin:8px 0 0!important; overflow-wrap:anywhere; } .ss-panel .ss-hint { opacity:.85; }
.ss-panel ol, .ss-panel ul { list-style:none!important; margin:10px 0 0!important; padding:0!important; }
.ss-panel li { display:flex; gap:10px; align-items:flex-start; padding:6px 0; margin:0!important; border-top:1px solid var(--border-color-primary,#444); }
.ss-panel small { font-size:.92em!important; }
.ss-panel li small { display:inline-block; opacity:.8; margin-left:10px; }
.ss-panel .ss-facts small { opacity:.75; }
#ss-main-actions button.secondary { background:transparent!important; border:1px solid var(--color-accent,#4a9eff)!important; color:var(--body-text-color)!important; }
.ss-panel .ss-icon { flex:0 0 1.2em; text-align:center; } .ss-panel .ss-name { flex:1 1 auto; min-width:0; }
.ss-panel .ss-side { flex:0 0 auto; opacity:.85; font-variant-numeric:tabular-nums; white-space:nowrap; }
.ss-panel li.todo { opacity:.65; } .ss-panel li.active { font-weight:600; } .ss-panel li.active small { font-weight:400; }
.ss-panel li.done .ss-icon, .ss-panel li.cached .ss-icon { color:#4caf50; } .ss-panel li.active .ss-icon { color:var(--color-accent,#4a9eff); }
.ss-panel li.failed .ss-icon { color:#e5534b; } .ss-panel li.stopped .ss-icon { color:#d9a23b; }
.ss-panel .ss-mini { height:4px; margin-top:6px; border-radius:2px; background:var(--border-color-primary,#444); overflow:hidden; }
.ss-panel .ss-mini i { display:block; height:100%; background:var(--color-accent,#4a9eff); transition:width .6s linear; }
.ss-panel .ss-mini.wait i { width:100%; opacity:.35; animation:ss-wait 1.6s ease-in-out infinite alternate; }
@keyframes ss-wait { from { opacity:.15; } to { opacity:.6; } }
@media (prefers-reduced-motion: reduce) { .ss-panel .ss-mini.wait i { animation:none; } .ss-panel i { transition:none!important; } }
.ss-panel .ss-next { margin-top:14px; } .ss-panel .ss-next h4 { margin:0!important; font-size:1em; }
.ss-panel .ss-next li small { display:block; margin:2px 0 0; }
.ss-panel .ss-next em { font-style:normal; font-size:.8em; margin-left:10px; padding:1px 8px; border-radius:9px; background:#2e7d32; color:#fff; white-space:nowrap; }
"""
