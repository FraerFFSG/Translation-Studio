"""«Я купила» or «я купил»: words a person says about himself depend on who speaks. Pitch alone mistakes a lively man for a
woman, so the name the user gives to a voice decides, and the lines already translated are put right without the translator."""
import re

NAMES = {
    'м': 'мужик|мужчина|парень|паренек|мальчик|муж|отец|папа|дед|дедушка|сын|брат|дядя|ведущий|рассказчик|диктор|блогер',
    'ж': 'женщина|девушка|девочка|жена|мать|мама|бабушка|дочь|дочка|сестра|тетя|ведущая|рассказчица',
}
# feminine, masculine: what the plain rule «купила — купил» does not give
IRREGULAR = [('шла', 'шёл'), ('могла', 'мог'), ('несла', 'нёс'), ('везла', 'вёз'), ('легла', 'лёг'), ('берегла', 'берёг'), ('привыкла', 'привык'),
             ('достигла', 'достиг'), ('стерла', 'стёр'), ('ползла', 'полз'), ('спасла', 'спас'), ('росла', 'рос'), ('исчезла', 'исчез'),
             ('погибла', 'погиб'), ('замерзла', 'замёрз'), ('промокла', 'промок'), ('вела', 'вёл'), ('обрела', 'обрёл'), ('цвела', 'цвёл')]
SHORT = [('рада', 'рад'), ('готова', 'готов'), ('должна', 'должен'), ('уверена', 'уверен'), ('согласна', 'согласен'), ('сама', 'сам'),
         ('права', 'прав'), ('благодарна', 'благодарен'), ('удивлена', 'удивлён'), ('вынуждена', 'вынужден'), ('влюблена', 'влюблён')]
NOT_VERBS = set('''сила школа скала пила игла стрела пчела мгла смола метла свекла шкала тела дела села стола угла пола стекла масла числа кресла весла
мотоцикла цикла зала канала сигнала материала футбола журнала металла финала
стол стул пол угол зал бал бокал канал сигнал материал футбол персонал журнал металл финал идеал протокол цикл мотоцикл квадроцикл потенциал
интервал арсенал мел тыл ствол узел котел орел козел посол дел сил школ тел сел кресел чисел мил вокзал скандал капитал'''.split())


def kind_of_name(name):
    """м or ж when the name says it: «Мужчина 2», «Мама»."""
    words = re.findall('[а-я]+', str(name).lower().replace('ё', 'е'))
    for kind, known in NAMES.items():
        if any(re.fullmatch(known, word) for word in words):
            return kind
    return ''


def _turn(word, kind):
    low = word.lower()
    if low in NOT_VERBS:
        return word
    source, target = (0, 1) if kind == 'м' else (1, 0)
    changed = low
    for pair in SHORT:
        if low == pair[source]:
            changed = pair[target]
    if changed == low:
        for pair in IRREGULAR:
            for old in {pair[source], pair[source].replace('ё', 'е')}:
                if low.endswith(old) and (len(low) > len(old) or old != 'вел'):
                    changed = low[:-len(old)]+pair[target]
                    break
            if changed != low:
                break
    if changed == low:
        if kind == 'м':
            changed = re.sub('([аеиоуыюяё])ла$', r'\1л', re.sub('([аеиоуыюяё])лась$', r'\1лся', low))
        else:
            changed = re.sub('([аеиоуыюяё])л$', r'\1ла', re.sub('([аеиоуыюяё])лся$', r'\1лась', low))
    return word if changed == low else word[0]+changed[1:]


def regender(text, kind):
    """The same line said by a man (м) or by a woman (ж): only clauses with «я» change."""
    if kind not in ('м', 'ж'):
        return text
    parts = re.split(r'([.,!?;:…—]+)', text)
    return ''.join(re.sub('[А-Яа-яЁё]+', lambda m: _turn(m[0], kind), part) if re.search(r'\bя\b', part, re.I) else part for part in parts)
