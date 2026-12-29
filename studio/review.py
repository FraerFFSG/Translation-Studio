"""A second pair of eyes on the translation before it is spoken: free checks here, and DeepSeek with the user's own key and consent.

Only text leaves the computer: the name of the video, the lines, who speaks and the translation. Nothing changes by itself: every
doubtful line gets a reason and a few variants, the user takes one, writes his own or keeps the line."""
import json
import os
import re
import time
from pathlib import Path

from . import grammar

URL, MODEL = 'https://api.deepseek.com/chat/completions', 'deepseek-flash'
SECRET = 'translation_studio_deepseek'
SETTINGS = Path(__file__).resolve().parents[1]/'user_settings.json'  # not in outputs: people clean that folder
BATCH, AROUND = 25, 30  # lines in one question, neighbours on each side for the sense
KINDS = {'смысл': 'Смысл', 'время': 'Время, лицо или род', 'калька': 'Так не говорят', 'шутка': 'Шутка или игра слов', 'имя': 'Имя или термин', 'варианты': 'Варианты'}

RULES = '''Ты опытный редактор русского дубляжа. Тебе дают реплики видео по порядку: номер, кто говорит, оригинал и черновой перевод после «=>». Оригинал записан распознавателем речи: в нём бывают ослышки, восстанавливай сказанное по смыслу. Реплики — куски речи по времени, фраза может продолжаться в следующей.
{task}
kind — одно из: «смысл» (перевод неверен или не вяжется с соседними репликами), «время» (не то время, лицо, число или род), «калька» (дословно, по-русски так не говорят), «шутка» (потеряна шутка, игра слов, идиома или отсылка), «имя» (искажено имя, марка или термин).
Требования к вариантам:
- готовая реплика для актёра: живая разговорная русская речь, без пояснений, скобок и кавычек вокруг;
- связана с соседними репликами; если слова уехали в чужую реплику, верни каждой её часть;
- не длиннее указанного числа знаков: столько актёр успеет сказать;
- кириллицей; латиницей только названия, которые так и пишут; род глаголов — по говорящему;
- непереводимую игру слов замени русской шуткой с тем же эффектом;
- грубость и откровенность оригинала передавай той же силы, не смягчай;
- первым ставь лучший вариант: самый верный по смыслу и при этом живой. Его могут взять не глядя, поэтому первые варианты соседних реплик должны складываться в связную речь.
Ответь только JSON: {{"lines":[{{"n":12,"kind":"шутка","why":"в чём дело, до 15 слов, по-русски","options":["вариант","другой вариант"]}}]}}.'''
FIND = '''Найди только реплики, которые нельзя озвучивать в таком виде. Хорошие и сносные пропускай, их обычно большинство; не придирайся к мелочам и вкусу. Для каждой найденной предложи два-три разных варианта. Если всё хорошо, ответь {"lines":[]}.'''
SUGGEST = '''Для каждой из указанных реплик предложи три разных варианта: лучший, поближе к оригиналу и повольнее (адаптация шутки или образа). В why скажи, что в оригинале трудно передать или что не так с черновиком.'''


class ReviewError(RuntimeError):
    pass


# ---- the key ----

def _store():
    from shared.utils import credentials  # WanGP keeps its own tokens there: Windows Credential Manager
    return credentials


def load_key():
    if key := os.environ.get('DEEPSEEK_API_KEY', '').strip():
        return key
    try:
        return _store().load_secret(SECRET).strip()
    except Exception:  # no credential manager on this computer
        return ''


def save_key(value):
    """An empty value forgets the key. Returns words for the user; the key itself goes nowhere else."""
    value = str(value or '').strip()
    if value and not re.fullmatch(r'[\x21-\x7e]{16,200}', value):
        raise ReviewError('Это не похоже на ключ DeepSeek: он выглядит как sk-… без пробелов.')
    try:
        if value:
            _store().save_secret(SECRET, value)
        else:
            _store().delete_secret(SECRET)
    except Exception as exc:
        raise ReviewError(f'Не удалось обратиться к хранилищу паролей Windows: {exc}') from None
    return 'Ключ DeepSeek сохранён.' if value else 'Ключ DeepSeek удалён.'


def load_consent():
    """The user has allowed once and for all to send the text of his videos."""
    try:
        return json.loads(SETTINGS.read_text(encoding='utf-8')).get('deepseek_consent') is True
    except (OSError, ValueError, AttributeError):
        return False


def save_consent(value):
    temporary = SETTINGS.with_suffix('.tmp')
    temporary.write_text(json.dumps({'deepseek_consent': bool(value)}), encoding='utf-8')
    os.replace(temporary, SETTINGS)


# ---- lines ----

def lines_of(manifest):
    """Every translated line of the film in its order."""
    from . import pipeline as p
    from .editor import voice_of
    voices, result = p.available_voices(manifest), []
    for scene in manifest.data['scenes']:
        texts = scene.get('ru') or []
        for i, segment in enumerate(scene.get('segments', [])):
            voice = voices.get(voice_of(scene, segment), {})
            result.append(dict(key=f'{scene["id"]}:{i+1}', segment=segment, who=voice.get('name', '?'), kind=grammar.kind_of_name(voice.get('name', '')) or voice.get('kind', ''),
                               text=segment['text'], ru=str(texts[i] or '').strip() if i < len(texts) else '', seconds=segment['end']-segment['start']))
    return result


def current(segment, text):
    """Variants for this very translation; an edited line has none."""
    found = segment.get('review')
    return found if found and found.get('ru') == str(text or '').strip() and found.get('options') else None


def undecided(manifest):
    """Lines whose variants still wait for the user."""
    return sum(bool(current(g, t)) for s in manifest.data['scenes'] for g, t in zip(s.get('segments', []), s.get('ru') or []))


def replaced(segment, text):
    """What stood here before the best variant was put in automatically."""
    auto = segment.get('auto')
    return auto['was'] if auto and auto.get('now') == str(text or '').strip() else None


def unchecked(manifest):
    """Positions of lines DeepSeek has not seen in their present wording; what the user wrote himself needs no check."""
    return [i for i, line in enumerate(lines_of(manifest)) if line['ru'] and line['ru'] not in [line['segment'].get(k) for k in ('review_ok', 'review_seen', 'by_user')]]


def take_best(manifest):
    """Put the best variant into every undecided line, except those the user has written himself. Returns how many."""
    from . import pipeline as p
    chosen = {}
    for line in lines_of(manifest):
        found = current(line['segment'], line['ru'])
        if found and line['segment'].get('by_user') != line['ru']:
            room = _room(line)*1.2  # DeepSeek puts the best first; a much too long one would sound rushed
            chosen[line['key']] = (line, next((o for o in found['options'] if len(o) <= room), found['options'][0]))
    if not chosen:
        return 0
    rows = p.translation_rows(manifest)
    for row in rows:
        if picked := chosen.get(f'{int(row[0][1:])}:{row[1]}'):
            row[5] = picked[1]
    p.save_translation(manifest, rows, p.translation_revision(manifest))
    for line, text in chosen.values():
        line['segment'].pop('review', None)
        line['segment'].update(auto=dict(was=line['ru'], now=text), review_seen=text)
    manifest.save()
    return len(chosen)


def put_back(manifest, key):
    """The user prefers what was there before the automatic choice."""
    from . import pipeline as p
    _, segment = p.find_line(manifest, key)
    was = (segment.pop('auto', None) or {}).get('was')
    if was is None:
        return False
    rows = p.translation_rows(manifest)
    for row in rows:
        if f'{int(row[0][1:])}:{row[1]}' == key:
            row[5] = was
    segment['review_ok'] = was
    p.save_translation(manifest, rows, p.translation_revision(manifest))
    manifest.save()
    return True


def quick(source, text, kind=''):
    """What is visible without any model."""
    source, text = str(source or '').strip(), str(text or '').strip()
    if not text:
        return ''
    if any(re.search('[а-яё]', word, re.I) and re.search('[a-z]', word, re.I) for word in re.findall(r'[A-Za-zА-Яа-яЁё]+', text)):
        return 'Латинские и русские буквы в одном слове'
    if re.match(r'[-–—][а-яё]', text):
        return 'Похоже на обрывок соседней реплики'
    if not re.search(r'[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]', source):  # their letters say more
        if len(text) > 2.3*len(source)+25:
            return 'Перевод намного длиннее оригинала'
        if len(source) > 45 and len(text) < .35*len(source):
            return 'Перевод намного короче оригинала'
    if kind in ('м', 'ж') and grammar.regender(text, kind) != text:
        return 'Род не подходит к голосу'
    return ''


# ---- the question and the answer ----

def _room(line):
    return max(12, round(max(line['seconds']*17, len(line['ru'])*1.05)))


def _show(number, line):
    kind = {'м': ', мужчина', 'ж': ', женщина'}.get(line['kind'], '')
    return f'{number} [{line["who"]}{kind}; до {_room(line)} знаков] {line["text"]}\n   => {line["ru"] or "—"}'


def question(title, lines, chosen, suggest=False):
    """Messages about the lines with these positions; numbers in the text are positions + 1."""
    wanted, low, high = set(chosen), max(0, min(chosen)-AROUND), min(len(lines), max(chosen)+AROUND+1)
    shown = [i for i in range(low, high) if any(abs(i-j) <= AROUND for j in wanted)] if suggest else range(low, high)
    talk = '\n'.join(_show(i+1, lines[i]) for i in shown)
    numbers = ', '.join(str(i+1) for i in sorted(wanted)) if suggest else f'{min(chosen)+1}–{max(chosen)+1}'
    ask = f'Видео: «{title}».\n\n{talk}\n\n' + (f'Предложи варианты для реплик: {numbers}. Остальные — только для понимания.' if suggest else f'Проверь реплики {numbers}. Остальные — только для понимания.')
    return [{'role': 'system', 'content': RULES.format(task=SUGGEST if suggest else FIND)}, {'role': 'user', 'content': ask}]


def parse(raw, lines, chosen):
    """{position: review}. Everything that cannot be spoken as it is, is thrown away."""
    match = re.search(r'\{.*\}', raw or '', re.S)
    answer = json.loads(match[0] if match else '')
    if not isinstance(answer, dict) or not isinstance(answer.get('lines'), list):
        raise ValueError('no lines')
    result, allowed = {}, set(chosen)
    for item in answer['lines']:
        try:
            i = int(item['n'])-1
        except (KeyError, TypeError, ValueError):
            continue
        if i not in allowed:
            continue
        options = []
        for option in item.get('options') if isinstance(item.get('options'), list) else []:
            option = ' '.join(str(option or '').split())
            if whole := re.fullmatch(r'[«"“]([^«»"“”]+)[»"”]', option):  # quotes around the whole line, not a title inside it
                option = whole[1].strip()
            if re.search('[а-яё]', option, re.I) and len(option) <= 600 and option not in options and option != lines[i]['ru']:
                options.append(option)
        if options:
            kind = str(item.get('kind') or '').strip().lower()
            result[i] = dict(kind=kind if kind in KINDS else 'смысл', why=' '.join(str(item.get('why') or '').split())[:200], options=options[:3], ru=lines[i]['ru'])
    return result


def ask(messages, key, send=None, wait=time.sleep):
    """One request to DeepSeek: (text of the answer, used tokens)."""
    import requests
    send = send or requests.post
    body = {'model': MODEL, 'messages': messages, 'response_format': {'type': 'json_object'}, 'thinking': {'type': 'enabled'}, 'reasoning_effort': 'high', 'max_tokens': 24000, 'stream': False}
    problem = ''
    for pause in (2, 6, 15, None):
        try:
            answer = send(URL, json=body, headers={'Authorization': f'Bearer {key}'}, timeout=(15, 300), allow_redirects=False)
        except requests.RequestException as exc:
            problem = f'Нет связи с DeepSeek ({type(exc).__name__}). Проверьте интернет и повторите.'
        else:
            if answer.status_code == 200:
                data = json.loads(answer.text)
                return data['choices'][0]['message'].get('content') or '', int((data.get('usage') or {}).get('total_tokens') or 0)
            if answer.status_code in (401, 403):
                raise ReviewError('DeepSeek не принял ключ. Проверьте его в разделе «Проверка перевода».')
            if answer.status_code == 402:
                raise ReviewError('На счёте DeepSeek закончились деньги. Пополните его на platform.deepseek.com и повторите.')
            problem = f'DeepSeek ответил ошибкой {answer.status_code}. Повторите позже.'
            if answer.status_code not in (408, 429) and answer.status_code < 500:
                break
        if pause is not None:
            wait(pause)
    raise ReviewError(problem)


def check(manifest, title, keys, key, log, ask=ask, workers=4, fresh=False):
    """keys: lines to suggest variants for; empty: look for doubtful lines in the whole translation. Saves after every answer.

    fresh: only lines DeepSeek has not seen yet, so that a repeated «Сделать всё сразу» is not paid for twice."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    lines = lines_of(manifest)
    suggest = bool(keys)
    chosen = [i for i, line in enumerate(lines) if (line['key'] in keys if suggest else line['ru'] and line['segment'].get('review_ok') != line['ru'])]
    if fresh:
        chosen = unchecked(manifest)
        if not chosen:
            return manifest.data.get('reviewed')
    if not chosen:
        raise ReviewError('Проверять нечего: перевода ещё нет или все реплики вы уже подтвердили.')
    size = 10 if suggest else BATCH
    groups = [chosen[at:at+size] for at in range(0, len(chosen), size)]
    done = found = tokens = 0
    failed, problem = 0, None
    log(f'DeepSeek читает перевод: готово 0/{len(chosen)} реплик')

    def work(group):
        used = 0
        for attempt in (1, 2):
            raw, count = ask(question(title, lines, group, suggest), key)
            used += count
            try:
                return parse(raw, lines, group), used
            except ValueError:
                continue
        return None, used
    with ThreadPoolExecutor(workers) as pool:
        waiting = {pool.submit(work, group): group for group in groups}
        for future in as_completed(waiting):
            group = waiting[future]
            try:
                answer, used = future.result()
            except ReviewError as exc:
                problem = exc
                for other in waiting:
                    other.cancel()
                break
            tokens += used
            done += len(group)
            if answer is None:
                failed += len(group)
            else:
                for i in group:
                    lines[i]['segment'].pop('review', None)
                    lines[i]['segment']['review_seen'] = lines[i]['ru']
                    if i in answer:
                        lines[i]['segment']['review'] = answer[i]
                        found += 1
                manifest.save()
            log(f'DeepSeek читает перевод: готово {done}/{len(chosen)} реплик')
    if problem:
        raise ReviewError(f'{problem} Проверенные реплики сохранены.' if done else str(problem))
    manifest.data['reviewed'] = dict(found=found, checked=done-failed, failed=failed, tokens=tokens, suggest=suggest)
    manifest.save()
    return manifest.data['reviewed']


def summary(manifest):
    last = manifest.data.get('reviewed') or {}
    if last.get('suggest'):
        text = f'Варианты готовы для реплик: {last.get("found", 0)}. Они под переводом: нажмите подходящий или впишите свой.'
    elif last.get('found'):
        text = f'Под вопросом реплик: {last["found"]} из {last["checked"]}. Варианты под переводом: нажмите подходящий, впишите свой или поставьте лучшие сразу кнопкой над таблицей.'
    else:
        text = f'Проверено реплик: {last.get("checked", 0)}. Сомнительных мест не найдено.'
    if last.get('failed'):
        text += f' Не удалось проверить: {last["failed"]}, повторите.'
    return text
