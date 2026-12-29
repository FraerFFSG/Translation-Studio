"""The table of lines: plain HTML with its own small script, because Gradio's grid selects cells instead of doing what was clicked."""
import hashlib
import json
from html import escape
from pathlib import Path
from urllib.parse import quote

from . import grammar, review
from . import pipeline as p
from .diagnostics import record

COLORS = ['#4a9eff', '#f0883e', '#3fb950', '#d2a8ff', '#f778ba', '#e3b341', '#39c5cf', '#8b949e']
BUTTONS = 3  # up to this many characters are buttons in each line, more become a list


def stamp(manifest):
    """Changes when the lines themselves change: edits made for an older recognition must not land in a newer one."""
    lines = [(s['id'], g['start'], g['text']) for s in manifest.data['scenes'] for g in s.get('segments', [])]
    return hashlib.sha256(json.dumps([manifest.folder.name, lines], ensure_ascii=False).encode()).hexdigest()[:16]


def media_url(path):
    if not path or not Path(path).is_file():
        return ''
    return f'/gradio_api/file={quote(str(Path(path).resolve()), safe="")}?v={int(Path(path).stat().st_mtime)}'


def voice_of(scene, segment):
    return segment.get('voice_override') or (f'MANUAL_S{scene["id"]:02d}' if scene.get('voice_sample') else segment.get('speaker')) or ''


def counts(manifest):
    result = {}
    for scene in manifest.data['scenes']:
        for segment in scene.get('segments', []):
            key = voice_of(scene, segment)
            result[key] = result.get(key, 0) + 1
    return result


def render(manifest=None):
    lines = sum(len(s.get('segments', [])) for s in manifest.data['scenes']) if manifest else 0
    if not lines:
        return "<div class='sl-empty'>Здесь появятся реплики после шага 1.</div>"
    voices = {k: v for k, v in p.available_voices(manifest).items()}
    color = {key: COLORS[i % len(COLORS)] for i, key in enumerate(voices)}
    used = counts(manifest)
    out = [f"<div class='sl' data-stamp='{stamp(manifest)}' data-buttons='{int(len(voices) <= BUTTONS)}'>"]

    found = summary(manifest)
    if found:
        advice = ('Если говорит кто-то ещё, нажмите «+ Персонаж» и отдайте ему его реплики.' if len(voices) < 2 else
                  'Послушайте ▶: если двое — один человек, объедините их; если кого-то не хватает, добавьте.')
        out.append(f"<div class='sl-found'>Голосов в видео: <b>{found}</b> <span>{advice}</span></div>")
    out.append("<div class='sl-cast'>")
    for key, voice in voices.items():
        sample = media_url(voice.get('sample'))
        play = f"<button type='button' class='sl-play' data-audio='{escape(sample)}' title='Послушать голос персонажа'>▶</button>" if sample else '<span></span>'
        note = '' if sample or not used.get(key) else 'голос возьмётся из его реплик'
        out.append(f"<label class='sl-person' data-voice='{escape(key)}' style='--who:{color[key]}'>{play}<input class='sl-name' value='{escape(voice['name'], quote=True)}' "
                   f"maxlength='40' title='Имя можно изменить прямо здесь. Если плагин принял мужчину за женщину или наоборот, начните имя со слова «Мужчина» или «Женщина»: «я купила» в его репликах станет «я купил»' spellcheck='false'><small>реплик: <b class='sl-count'>{used.get(key, 0)}</b></small><small class='sl-hint'>{note}</small>"
                   + ("<select class='sl-merge' title='Все реплики перейдут к выбранному персонажу'><option value=''>Это тот же человек, что…</option>"
                      + ''.join(f"<option value='{escape(k)}'>{escape(v['name'])}</option>" for k, v in voices.items() if k != key) + '</select>'
                      if len(voices) > 1 and not key.startswith('MANUAL_') else '') + '</label>')
    out.append("<button type='button' class='sl-add' title='Если говорит кто-то ещё: добавьте его и отметьте его реплики'>+ Персонаж</button></div>")

    open_lines = review.undecided(manifest)
    out.append("<div class='sl-bar'><span class='sl-tools'><select class='sl-filter' title='Какие реплики показать'><option value=''>Все реплики</option><option value='!'>Только отмеченные для проверки</option>"
               + ''.join(f"<option value='{escape(k)}'>{escape(v['name'])}</option>" for k, v in voices.items())
               + ("<option value='~'>Заменённые DeepSeek</option>" if any(review.replaced(g, t) is not None for s in manifest.data['scenes'] for g, t in zip(s.get('segments', []), s.get('ru') or [])) else '')
               + "</select><input class='sl-search' type='search' placeholder='Найти слово'></span>"
               + (f"<button type='button' class='sl-best' title='Во все неразобранные реплики встанет лучший по смыслу вариант DeepSeek. Реплики, которые вы написали сами, не изменятся. Любую замену можно вернуть.'>Поставить лучшие варианты: {open_lines}</button>" if open_lines else '') +
               "<span class='sl-picked' hidden><b></b> → назначить: <span class='sl-assign'></span><button type='button' class='sl-suggest' title='DeepSeek предложит по три варианта для отмеченных реплик'>Варианты перевода</button><button type='button' class='sl-unpick'>Снять отметки</button></span><span class='sl-state'></span></div>")

    out.append("<div class='sl-rows'>")
    for scene in manifest.data['scenes']:
        texts = scene.get('ru') or []
        for i, segment in enumerate(scene.get('segments', [])):
            key, who = f'{scene["id"]}:{i+1}', voice_of(scene, segment)
            minutes, seconds = divmod(segment['start'], 60)
            entry = scene.get('speech_lines', {}).get(f'{segment["start"]:.3f}:{segment["end"]:.3f}', {})
            spoken = media_url(entry.get('fitted')) if scene.get('dub_audio') else ''
            options = ''.join(f"<option value='{escape(k)}'{' selected' if k == who else ''}>{escape(v['name'])}</option>" for k, v in voices.items())
            choice = (''.join(f"<button type='button' class='sl-who{' on' if k == who else ''}' data-voice='{escape(k)}' style='--who:{color[k]}'>{escape(v['name'])}</button>" for k, v in voices.items())
                      if len(voices) <= BUTTONS else f"<select class='sl-whose'><option value=''{'' if who else ' selected'} disabled>— кто? —</option>{options}</select>")
            text = str(texts[i] or '') if i < len(texts) else ''
            voice = voices.get(who, {})
            note = p.line_note(scene, segment, text, grammar.kind_of_name(voice.get('name', '')) or voice.get('kind', ''))
            advice, was = review.current(segment, text), review.replaced(segment, text)
            out.append(
                f"<div class='sl-row' data-key='{key}' data-voice='{escape(who)}' data-start='{segment['start']}' data-end='{segment['end']}' data-take='{int(segment.get('tts_revision', 0))}' style='--who:{color.get(who, 'transparent')}'>"
                f"<input type='checkbox' class='sl-pick' title='Отметить. С Shift отметится весь промежуток'>"
                f"<div class='sl-time'><button type='button' class='sl-play' data-source='1' title='Послушать в исходном видео'>▶</button><span>{int(minutes):02d}:{seconds:04.1f}<small>{segment['end']-segment['start']:.1f} с</small></span></div>"
                f"<div class='sl-voice'>{choice}</div>"
                f"<div class='sl-source'>{escape(segment['text'])}</div>"
                f"<div class='sl-target'><textarea rows='1' placeholder='Без перевода реплика не озвучится'>{escape(text)}</textarea>"
                + (f"<div class='sl-note'>{escape(note)}</div>" if note else '')
                + (f"<div class='sl-advice'><div><b>{escape(review.KINDS.get(advice['kind'], ''))}.</b> {escape(advice['why'])}</div>"
                   + ''.join(f"<button type='button' class='sl-take' title='Поставить этот вариант; потом его можно поправить'>{escape(option)}</button>" for option in advice['options'])
                   + "<button type='button' class='sl-keep'>Оставить как есть</button></div>" if advice else '')
                + (f"<div class='sl-was'>DeepSeek заменил. Было: «{escape(was)}» <button type='button' class='sl-back'>Вернуть</button></div>" if was is not None else '')
                + (f"<div class='sl-dub'><button type='button' class='sl-play' data-audio='{escape(spoken)}'>▶ по-русски</button><button type='button' class='sl-again' title='Шаг 2 произнесёт эту реплику заново'>Новый дубль</button></div>" if spoken else '')
                + '</div></div>')
    out.append('</div></div>')
    return ''.join(out)


def assign(manifest, keys, voice):
    voices = p.available_voices(manifest)
    if voice not in voices:
        raise ValueError('Такого персонажа уже нет. Обновите страницу.')
    for key in keys:
        scene, segment = p.find_line(manifest, key)
        automatic = segment.get('speaker') == voice and not scene.get('voice_sample')
        segment['voice_override'] = '' if automatic else voice
        segment['voice_checked'] = True  # the next analysis must not change it
        segment.pop('voice_assignment_warning', None)  # the user has settled it
        p.invalidate_dub(manifest, scene)


def merge(manifest, voice, into):
    """Two voices turned out to be one person: all lines go to the other one."""
    voices = p.available_voices(manifest)
    if voice == into or voice not in voices or into not in voices or voice.startswith('MANUAL_'):
        raise ValueError('Этих персонажей объединить нельзя. Обновите страницу.')
    count = 0
    for scene in manifest.data['scenes']:
        mine = [g for g in scene.get('segments', []) if voice_of(scene, g) == voice]
        for segment in mine:
            segment.update(voice_override=into, voice_checked=True)
            segment.pop('voice_assignment_warning', None)
        for segment in scene.get('segments', []):  # both halves, or the next analysis would tell them apart again
            if voice_of(scene, segment) == into:
                segment['voice_checked'] = True
        for segment in scene.get('segments', []):  # nothing may point to the removed voice
            if segment.get('speaker') == voice:
                segment['speaker'] = into
                segment.pop('original_voice_sample', None)
                if voices[into].get('sample'):
                    segment['original_voice_sample'] = voices[into]['sample']
        if mine:
            p.invalidate_dub(manifest, scene)
        count += len(mine)
    manifest.data.get('voices', {}).pop(voice, None)
    manifest.data.get('voice_names', {}).pop(voice, None)
    return count


def regender_lines(manifest, voice, before):
    """The new name tells that a man speaks and not a woman, or the other way round: put «я купила» right in the translation."""
    kind = grammar.kind_of_name(p.available_voices(manifest)[voice]['name'])
    if not kind or kind == before:
        return 0
    count = 0
    for scene in manifest.data['scenes']:
        texts = scene.get('ru') or []
        for i, segment in enumerate(scene.get('segments', [])[:len(texts)]):
            better = grammar.regender(str(texts[i] or ''), kind)
            if voice_of(scene, segment) == voice and better != str(texts[i] or ''):
                texts[i] = better
                count += 1
                p.invalidate_dub(manifest, scene)
    if count:
        p.write_srt(manifest, manifest.data['scenes'])
    return count


def summary(manifest):
    """«Голосов в видео: 3»: how many people really have lines."""
    return len([voice for voice, lines in counts(manifest).items() if voice and lines])


def add_person(manifest, voice, name):
    voices = manifest.data.setdefault('voices', {})
    if voice not in voices:
        voices[voice] = {'name': name, 'sample': '', 'added': True}


def apply(manifest, payload):
    """Changes sent by the page; the same message may come twice. Returns (answer for the page, words for the user).

    answer['redraw'] asks for a new table."""
    try:
        data = json.loads(payload or '')
    except ValueError:
        return None, ''
    actions = data.get('actions') or []
    if not actions:
        return None, ''
    answer = {'n': data.get('n', 0), 'done': max(a['seq'] for a in actions)}
    if data.get('stamp') != stamp(manifest):
        return {**answer, 'stale': True, 'redraw': True}, 'Реплики уже изменились, поэтому прежняя правка не применена.'
    texts, words = {}, ''
    for action in actions:
        kind = action.get('type')
        if kind == 'text':
            texts[action['key']] = ' '.join(str(action.get('text') or '').split())
            p.find_line(manifest, action['key'])[1]['by_user'] = texts[action['key']]
        elif kind == 'voice':
            assign(manifest, action['keys'], action['voice'])
            count = len(action['keys'])
            words = f'Персонаж изменён, реплик: {count}. Шаг 2 озвучит заново только их.'
        elif kind == 'name':
            if action['voice'] in p.available_voices(manifest) and str(action.get('name') or '').strip():
                before = p.available_voices(manifest)[action['voice']]
                manifest.data.setdefault('voice_names', {})[action['voice']] = str(action['name']).strip()[:40]
                words = 'Имя персонажа сохранено.'
                count = regender_lines(manifest, action['voice'], grammar.kind_of_name(before['name']) or before.get('kind'))
                if count:
                    answer['redraw'] = True
                    words += f' Исправлено реплик, где он говорит о себе: {count}. Шаг 2 озвучит заново только их.'
        elif kind == 'merge':
            if action['voice'] in p.available_voices(manifest):  # the page may repeat itself
                name = p.available_voices(manifest).get(action['into'], {}).get('name', '')
                count = merge(manifest, action['voice'], action['into'])
                words = f'Персонажи объединены, реплик передано: {count}. Теперь их произносит «{name}».'
            answer['redraw'] = True
        elif kind == 'person':
            add_person(manifest, action['voice'], str(action.get('name') or '').strip()[:40] or 'Новый персонаж')
            answer['redraw'] = True
            words = 'Персонаж добавлен. Отметьте его реплики: голос для озвучки возьмётся из них.'
        elif kind == 'keep':
            scene, segment = p.find_line(manifest, action['key'])
            segment.pop('review', None)
            segment['review_ok'] = str((scene.get('ru') or [])[int(str(action['key']).split(':')[1])-1] or '').strip()
            words = 'Реплика оставлена как есть.'
        elif kind == 'best':
            count = review.take_best(manifest)
            answer['redraw'] = True
            words = f'Поставлено лучших вариантов: {count}. Прежний перевод виден под репликами. Шаг 2 соберёт фильм.' if count else 'Неразобранных вариантов нет.'
        elif kind == 'back':
            review.put_back(manifest, action['key'])
            answer['redraw'] = True
            words = 'Прежний перевод реплики возвращён.'
        elif kind == 'take':
            scene, segment = p.find_line(manifest, action['key'])
            if int(segment.get('tts_revision', 0)) < int(action['take']):
                segment['tts_revision'] = int(action['take'])
                p.invalidate_dub(manifest, scene)
            words = 'Реплика отмечена. Шаг 2 запишет для неё новый дубль.'
    manifest.save()
    if texts:
        rows = p.translation_rows(manifest)
        for row in rows:
            key = f'{int(row[0][1:])}:{row[1]}'
            row[5] = texts.get(key, row[5])
        if p.save_translation(manifest, rows, p.translation_revision(manifest)):
            words = 'Правка сохранена. Шаг 2 озвучит заново только изменённые реплики.'
    record('line_editor', 'saved', project=str(manifest.folder), actions=[{**a, 'text': str(a.get('text', ''))[:80]} for a in actions][:20])
    return answer, words


CSS = """
#ss-lines { overflow:visible!important; }
.ss-hidden { display:none!important; }
.sl { font-size:15px; line-height:1.45; color:var(--body-text-color); --line:var(--border-color-primary,#444); }
.sl button, .sl select, .sl input, .sl textarea { font:inherit; color:inherit; }
.sl-empty { padding:18px; opacity:.7; border:1px dashed var(--border-color-primary,#444); border-radius:8px; }
.sl-found { margin-bottom:8px; } .sl-found b { font-size:1.15em; } .sl-found span { margin-left:8px; opacity:.75; font-size:.92em; }
.sl .sl-merge { grid-column:1/-1; width:100%; padding:2px 6px; font-size:.85em; opacity:.75; border:1px solid transparent; border-radius:6px; background:transparent; cursor:pointer; } .sl .sl-merge:hover, .sl .sl-merge:focus { opacity:1; border-color:var(--line); background:var(--input-background-fill); }
.sl-cast { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:10px; }
.sl-person { display:grid; grid-template-columns:auto minmax(120px,190px) auto; align-items:center; gap:2px 8px; padding:7px 10px; border:1px solid var(--line); border-left:5px solid var(--who); border-radius:8px; background:var(--block-background-fill); }
.sl-person small { opacity:.75; white-space:nowrap; } .sl-person .sl-hint { grid-column:1/-1; padding-left:6px; } .sl-person .sl-hint:empty { display:none; }
.sl .sl-name { width:100%; padding:3px 6px; font-weight:600; border:1px solid transparent; border-radius:5px; background:transparent; }
.sl .sl-name:hover, .sl .sl-name:focus { border-color:var(--line); background:var(--input-background-fill); }
.sl .sl-add, .sl .sl-unpick, .sl .sl-suggest, .sl .sl-again { padding:4px 12px!important; white-space:nowrap; border:1px dashed var(--line); border-radius:8px; background:transparent; cursor:pointer; }
.sl-bar { position:sticky; top:0; z-index:5; display:flex; flex-wrap:wrap; gap:8px 14px; align-items:center; min-height:46px; padding:6px 8px; border:1px solid var(--line); border-radius:8px 8px 0 0; background:var(--background-fill-secondary,var(--block-background-fill)); }
.sl-tools { display:flex; gap:8px; } .sl .sl-filter, .sl .sl-search, .sl .sl-whose { padding:4px 8px; border:1px solid var(--line); border-radius:6px; background:var(--input-background-fill); }
.sl-picked[hidden] { display:none; } .sl-picked { display:flex; flex-wrap:wrap; gap:6px; align-items:center; } .sl-assign { display:inline-flex; flex-wrap:wrap; gap:5px; }
.sl-state { margin-left:auto; font-size:.9em; opacity:.8; } .sl-state.bad { color:#e5534b; opacity:1; }
.sl-rows { max-height:76vh; overflow-y:auto; border:1px solid var(--line); border-top:0; border-radius:0 0 8px 8px; }
.sl-row { display:grid; grid-template-columns:20px 92px 190px minmax(0,1fr) minmax(0,1.6fr); gap:10px; align-items:start; padding:7px 10px 7px 8px; border-left:5px solid var(--who); border-bottom:1px solid var(--line); }
.sl-row:last-child { border-bottom:0; } .sl-row[hidden] { display:none; } .sl-row.picked { background:color-mix(in srgb,var(--color-accent,#4a9eff) 14%,transparent); } .sl-row.playing { background:color-mix(in srgb,#3fb950 14%,transparent); }
.sl .sl-pick { appearance:auto!important; width:18px; height:18px; margin:7px 0 0; background:none!important; accent-color:var(--color-accent,#4a9eff); cursor:pointer; }
.sl-time { display:flex; gap:7px; align-items:flex-start; font-variant-numeric:tabular-nums; } .sl-time small { display:block; opacity:.65; }
.sl .sl-play { min-width:28px; height:28px; padding:0 7px; border:1px solid var(--line); border-radius:6px; background:transparent; cursor:pointer; line-height:1; } .sl .sl-play:hover, .sl-add:hover, .sl-again:hover { border-color:var(--color-accent,#4a9eff); }
.sl-voice { display:flex; flex-wrap:wrap; gap:4px; padding-top:2px; } .sl .sl-whose { width:100%; padding:4px; }
.sl .sl-who { padding:3px 8px; border:1px solid var(--line); border-radius:6px; background:transparent; cursor:pointer; opacity:.6; text-align:left; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; max-width:100%; }
.sl .sl-voice .sl-who { flex:1 1 auto; padding:3px 5px; text-align:center; }
.sl .sl-who:hover { opacity:1; border-color:var(--who); } .sl .sl-who.on, .sl-assign .sl-who { opacity:1; border-color:var(--who); } .sl .sl-who.on { font-weight:600; background:color-mix(in srgb,var(--who) 24%,transparent); }
.sl-source { padding-top:4px; overflow-wrap:anywhere; user-select:text; }
.sl .sl-target textarea { display:block; width:100%; min-height:33px; padding:4px 8px; border:1px solid var(--line); border-radius:6px; background:var(--input-background-fill); resize:none; overflow:hidden; field-sizing:content; }
.sl .sl-target textarea:focus { outline:2px solid var(--color-accent,#4a9eff); outline-offset:-1px; }
.sl .sl-note { margin-top:3px; font-size:.88em; color:#c98a1b!important; } .sl .sl-advice { margin-top:5px; padding:7px 9px; display:flex; flex-direction:column; gap:5px; align-items:flex-start; border-left:3px solid #c98a1b; border-radius:0 6px 6px 0; background:color-mix(in srgb,#c98a1b 10%,transparent); font-size:.94em; }
.sl .sl-take { padding:4px 10px; text-align:left; white-space:normal; border:1px solid var(--line); border-radius:8px; background:var(--input-background-fill); cursor:pointer; } .sl .sl-take:hover { border-color:var(--color-accent,#4a9eff); }
.sl .sl-best { padding:5px 14px; font-weight:600; border:1px solid var(--color-accent,#4a9eff); border-radius:8px; background:color-mix(in srgb,var(--color-accent,#4a9eff) 14%,transparent); cursor:pointer; } .sl .sl-best:disabled { opacity:.5; }
.sl-was { margin-top:3px; font-size:.88em; opacity:.8; } .sl .sl-back { padding:0 4px; border:0; background:transparent; text-decoration:underline; cursor:pointer; }
.sl .sl-keep { padding:2px 4px; border:0; background:transparent; opacity:.75; text-decoration:underline; cursor:pointer; } .sl .sl-keep:hover { opacity:1; }
.sl-dub { display:flex; gap:6px; margin-top:4px; font-size:.88em; } 
@media (max-width:900px) { .sl-row { grid-template-columns:20px 92px 1fr; } .sl-source, .sl-target { grid-column:2/-1; } }
"""
