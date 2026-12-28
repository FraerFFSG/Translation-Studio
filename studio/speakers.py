"""Who says each line: the voice print of the whole line together with its pitch.

WanGP's own diarization compares one-second windows and joins them by their worst match: a child and a mother end up as one
person while shouts become the second. A line is long enough to be recognised as a whole."""
import re

import numpy as np

RATE = 16000
PITCH_SPREAD = .22  # octaves: how far a voice usually strays from its middle
UNSURE = .12
UNSURE_AMONG_MANY = .07  # the second best is always closer when there are many voices
AROUND, NEARBY = 30, .08  # seconds and similarity: who talks in this part of the film


def pitch(audio, rate=RATE):
    """Median pitch of voiced speech in Hz, 0 when there is too little of it."""
    size, step = int(.04*rate), int(.01*rate)
    if len(audio) < size+step:
        return 0.
    window = np.hanning(size)
    frames = np.lib.stride_tricks.sliding_window_view(np.asarray(audio[:60*rate], dtype='float32'), size)[::step]
    frames = frames - frames.mean(axis=1, keepdims=True)
    loud = np.sqrt((frames**2).mean(axis=1))
    same = np.fft.irfft(np.abs(np.fft.rfft(frames*window, 4*size))**2)[:, :size]
    own = np.fft.irfft(np.abs(np.fft.rfft(window, 4*size))**2)[:size]
    same = same / (own + 1e-9*own[0])
    same /= same[:, :1] + 1e-12
    low, high = rate//600, rate//80
    part = same[:, low:high]
    best = part.max(axis=1)
    peaks = (part[:, 1:-1] > part[:, :-2]) & (part[:, 1:-1] >= part[:, 2:]) & (part[:, 1:-1] > .85*best[:, None])
    lag = np.where(peaks.any(axis=1), peaks.argmax(axis=1)+1, part.argmax(axis=1)) + low
    voiced = (best > .6) & (loud > .25*np.percentile(loud, 90))
    return float(np.median(rate/lag[voiced])) if voiced.sum() > 8 else 0.


def kind(hz):
    """д, ж or м: enough for a name and for Russian verb endings; empty when the pitch is unknown."""
    return '' if hz <= 0 else 'д' if hz >= 265 else 'ж' if hz >= 165 else 'м'


def aliases(kinds):
    """{voice: kind} -> {voice: «Женщина», «Ребёнок 2»…}"""
    words = {'д': 'Ребёнок', 'ж': 'Женщина', 'м': 'Мужчина', '': 'Персонаж'}
    many = {k: sum(v == k for v in kinds.values()) for k in words}
    seen, result = {}, {}
    for voice, k in kinds.items():
        seen[k] = seen.get(k, 0)+1
        result[voice] = words[k] + (f' {seen[k]}' if many[k] > 1 or not k else '')
    return result


def _unit(rows):
    return rows / (np.linalg.norm(rows, axis=-1, keepdims=True)+1e-9)


def _means(prints, weight, labels, centres):
    return _unit(np.stack([(prints[labels == j]*weight[labels == j, None]).sum(axis=0) if (labels == j).any() else centres[j] for j in range(len(centres))]))


def _groups(prints, weight, count, tries=40):
    """Spherical k-means with careful starts; the same input always gives the same answer."""
    random = np.random.default_rng(0)
    best = None
    for _ in range(tries):
        chosen = [random.choice(len(prints), p=weight/weight.sum())]
        while len(chosen) < count:
            far = np.clip(1-(prints@prints[chosen].T).max(axis=1), 0, None)*weight
            chosen.append(random.choice(len(prints), p=far/far.sum()) if far.sum() > 1e-9 else random.integers(len(prints)))
        centres = prints[chosen]
        for _ in range(50):
            labels = (prints@centres.T).argmax(axis=1)
            moved = _means(prints, weight, labels, centres)
            if np.allclose(moved, centres):
                break
            centres = moved
        score = float(((prints@centres.T).max(axis=1)*weight).sum())
        if best is None or score > best[0]+1e-9:
            best = (score, centres)
    return best[1]


def scores(prints, hertz, centres, middles):
    """Similarity to every voice; the pitch decides where the prints hesitate."""
    result = prints@centres.T
    known = np.asarray(hertz) > 0
    if known.any():
        distance = np.zeros_like(result)
        for j, middle in enumerate(middles):
            if middle > 0:
                distance[known, j] = -((np.log2(np.asarray(hertz)[known]/middle)/PITCH_SPREAD)**2)/2
        distance -= distance.max(axis=1, keepdims=True)
        result = result + .03*np.clip(distance, -4, 0)
    return result


def find_voices(prints, seconds, hertz, fixed=None, same=.55, other=.4):
    """How many people speak, found from the lines themselves: [(line numbers, voice set by the user or None)], the most talkative first.

    Prints of one person differ a lot between a calm and a shouted line, and short lines are noisy. So groups are compared with each other
    in relation to how much their own lines agree: about .6-.9 for one person, below .5 for two. A few lines make a voice of their own
    only when they are clearly unlike everybody else: a missed bit part is spoken by a neighbour, a false one clutters the table."""
    from scipy.cluster.hierarchy import fcluster, linkage
    seconds, hertz, fixed = np.asarray(seconds, dtype='float64'), np.asarray(hertz, dtype='float64'), fixed or {}
    weight = np.sqrt(np.clip(seconds, .2, 4))
    alike = prints@prints.T
    clear = [i for i in range(len(prints)) if i not in fixed and seconds[i] >= 1.2]
    if not clear and not fixed:
        clear = list(np.argsort(-seconds)[:8])

    def agreement(lines):
        """Mean similarity inside one group; for a few lines the usual one weighs in."""
        if len(lines) < 2:
            return .46
        pairs = np.outer(weight[lines], weight[lines])
        np.fill_diagonal(pairs, 0)
        count = len(lines)*(len(lines)-1)/2
        return max(.3, (float((alike[np.ix_(lines, lines)]*pairs).sum()/pairs.sum())*count+.46*3)/(count+3))

    def likeness(a, b):
        a, b = a[0], b[0]
        across = float((alike[np.ix_(a, b)]*np.outer(weight[a], weight[b])).sum())/(weight[a].sum()*weight[b].sum())
        return across/np.sqrt(agreement(a)*agreement(b))
    labels = fcluster(linkage(prints[clear], 'average', metric='cosine'), .62, 'distance') if len(clear) > 1 else np.ones(len(clear))
    groups = [(np.array([i for i, label in zip(clear, labels) if label == n]), None) for n in sorted(set(labels))]
    voices = [(np.array([i for i, v in fixed.items() if v == voice]), voice) for voice in sorted(set(fixed.values()))]
    voices += [g for g in groups if len(g[0]) >= 3]
    if not voices:
        voices = [max(groups, key=lambda g: seconds[g[0]].sum())]
    rest = [g for g in groups if not any(g is v for v in voices)]
    table = np.full((len(voices), len(voices)), -1.)
    allowed = lambda a, b: a[1] is None or b[1] is None  # the user has told these two apart
    for i in range(len(voices)):
        for j in range(i+1, len(voices)):
            table[i, j] = likeness(voices[i], voices[j]) if allowed(voices[i], voices[j]) else -1
    while len(voices) > 1:
        i, j = np.unravel_index(table.argmax(), table.shape)
        if table[i, j] < same:
            break
        voices[i] = (np.concatenate([voices[i][0], voices[j][0]]), voices[i][1] if voices[i][1] is not None else voices[j][1])
        del voices[j]
        table = np.delete(np.delete(table, j, 0), j, 1)
        for k in range(len(voices)):
            if k != i:
                table[min(i, k), max(i, k)] = likeness(voices[i], voices[k]) if allowed(voices[i], voices[k]) else -1
    strangers = []
    for group in sorted(rest, key=lambda g: -seconds[g[0]].sum()):
        near = [likeness(group, voice) for voice in voices]
        best = int(np.argmax(near))
        if len(group[0]) >= 2 and seconds[group[0]].sum() >= 3 and near[best] < other:
            voices.append(group)
        elif near[best] >= same:
            voices[best] = (np.concatenate([voices[best][0], group[0]]), voices[best][1])
        else:
            strangers.extend(group[0])
    # Men with a line or two each: one voice for them is better than a woman's.
    middle = lambda lines: float(np.median(hertz[lines][hertz[lines] > 0])) if (hertz[lines] > 0).any() else 0.
    if all(kind(middle(lines)) in 'дж' for lines, _ in voices):
        men = np.array([i for i in strangers if 0 < hertz[i] < 150], dtype=int)
        if len(men) >= 2 and seconds[men].sum() >= 2.5:
            voices.append((men, None))
    return sorted(voices, key=lambda v: -seconds[v[0]].sum())


def _numbers(groups, voters, weight):
    """A number for every group: the user's own, then the one most of its lines had before, then the next free one."""
    result = [voice for _, voice in groups]
    votes = sorted(((sum(weight[i] for i in lines if voters.get(i) == voice), -n, voice) for n, (lines, own) in enumerate(groups) if own is None
                    for voice in set(voters.values())), reverse=True)
    for value, n, voice in votes:
        if value > 0 and result[-n] is None and voice not in result:
            result[-n] = voice
    free = (v for v in range(10**6) if v not in result and v not in voters.values())
    return [next(free) if v is None else v for v in result]


def recognise(prints, seconds, hertz, count=None, fixed=None, former=None, starts=None):
    """(voice number of every line, how sure it is, centres, middle pitches, numbers of the centres).

    count: number of voices, None to find it out; fixed: {line: voice} set by the user, never changed;
    former: {line: voice} of the previous analysis, keeps the numbers;
    starts: when the lines begin. A doubtful one is given to somebody who talks in this part of the film."""
    prints, seconds, hertz = _unit(np.asarray(prints, dtype='float64')), np.asarray(seconds, dtype='float64'), np.asarray(hertz, dtype='float64')
    fixed, former = fixed or {}, former or {}
    weight = np.sqrt(np.clip(seconds, .2, 4))
    found = find_voices(prints, seconds, hertz, fixed)
    if count and len(found) != count:
        count = max(1, min(max(count, len(set(fixed.values()))), len(prints)))
        labels = (prints@_groups(prints, weight, count).T).argmax(axis=1)
        own, taken = [None]*count, set()
        for voice in sorted(set(fixed.values())):  # each voice of the user gets the group that holds most of its lines
            share = np.bincount(labels[[i for i, v in fixed.items() if v == voice]], minlength=count).astype(float)
            share[list(taken)] = -1
            own[int(share.argmax())] = voice
            taken.add(int(share.argmax()))
        found = [(np.array([i for i in range(len(prints)) if (fixed[i] == own[j] if i in fixed else labels[i] == j)], dtype=int), own[j]) for j in range(count)]
        found = sorted((g for g in found if len(g[0])), key=lambda g: -seconds[g[0]].sum())
    ids = np.array(_numbers(found, former, weight))
    centres = _unit(np.stack([(prints[lines]*weight[lines, None]).sum(axis=0) for lines, _ in found]))
    place = {int(voice): j for j, voice in enumerate(ids)}
    pinned = np.array([place[fixed[i]] if i in fixed else -1 for i in range(len(prints))])
    middle = lambda chosen: float(np.median(hertz[chosen & (hertz > 0)])) if (chosen & (hertz > 0)).any() else 0.
    core = np.full(len(prints), -1)
    for j, (lines, _) in enumerate(found):
        core[lines] = j
    middles = [middle(core == j) for j in range(len(ids))]
    for _ in range(3):  # not to the end: noisy short lines would pull small voices away
        rating = scores(prints, hertz, centres, middles)
        labels = np.where(pinned >= 0, pinned, rating.argmax(axis=1))
        sure = (labels == core) | (pinned >= 0)
        centres = _means(prints, weight, np.where(sure, labels, -1), centres)
        middles = [middle(sure & (labels == j)) or middles[j] for j in range(len(ids))]
    margin = lambda: np.diff(np.sort(rating, axis=1)[:, -2:], axis=1)[:, 0] if len(ids) > 1 else np.ones(len(prints))
    if starts is not None and len(ids) > 2:
        at, clear = np.asarray(starts, dtype='float64'), (margin() >= UNSURE) & (seconds >= .8) | (pinned >= 0)
        for i in np.where(~clear)[0]:
            around = clear & (np.abs(at-at[i]) < AROUND)
            rating[i, np.unique(labels[around])] += NEARBY
        labels = np.where(pinned >= 0, pinned, rating.argmax(axis=1))
    certain = margin()
    return ids[labels], np.where(pinned >= 0, 1., certain), centres, middles, ids


def pieces(segment, shortest=.35):
    """Sentences inside a line: a different person may answer in the same line."""
    words = segment.get('words') or []
    groups = []
    for word in words:
        if groups and (word['start']-groups[-1][-1]['end'] > .9 or re.search(r'[.!?…,]$', groups[-1][-1]['word'].strip())) and groups[-1][-1]['end']-groups[-1][0]['start'] >= shortest:
            groups.append([word])
        elif groups:
            groups[-1].append(word)
        else:
            groups.append([word])
    if len(groups) > 1 and groups[-1][-1]['end']-groups[-1][0]['start'] < shortest:
        groups[-2].extend(groups.pop())
    return groups


def split(segment, groups, labels, sure):
    """Cut a line where the voice really changes."""
    joined = [[labels[0], sure[0], list(groups[0])]]
    for group, label, certain in zip(groups[1:], labels[1:], sure[1:]):
        if label == joined[-1][0] or min(certain, joined[-1][1]) < UNSURE:
            joined[-1][2].extend(group)
            if certain > joined[-1][1]:
                joined[-1][:2] = [label, certain]
        else:
            joined.append([label, certain, list(group)])
    if len(joined) < 2:
        return [segment]
    edges = [segment['start']] + [round((a[2][-1]['end']+b[2][0]['start'])/2, 3) for a, b in zip(joined, joined[1:])] + [segment['end']]
    return [dict(segment, start=edges[i], end=edges[i+1], words=words, text=''.join(w['word'] for w in words).strip(), speaker_split=True) for i, (_, _, words) in enumerate(joined)]


class VoicePrints:
    """WanGP's segmentation and voice-print models over one recording."""
    def __init__(self, audio):
        import torch
        from preprocessing.speaker_separator import diarization as native
        self.native, self.torch, self.audio = native, torch, np.ascontiguousarray(audio, dtype=np.float32)

    def __enter__(self):
        self.segmentation, self.model, self.manager = self.native._load()
        return self

    def __exit__(self, *_):
        self.native._release(self.manager)

    def _run(self, work):
        with self.torch.inference_mode(), self.native.runtime.execution_scope(lambda: None), self.native._full_fp32():
            return work(self.torch.from_numpy(self.audio).to(self.native.runtime.execution_device(self.segmentation)))

    def crowd(self):
        """How many people talk at once, one number every 270 samples."""
        labels = self._run(lambda audio: self.native._segment(self.segmentation, audio))
        counts, weight = self.native._overlap_add(labels, 3)
        return counts.sum(axis=1)/(weight+1e-9)

    def prints(self, spans):
        """(voice prints, numbers of the spans that have one)"""
        ranges = [[(max(0, int(a*RATE)), min(len(self.audio), int(b*RATE)))] for a, b in spans]
        wide = [i for i, r in enumerate(ranges) if r[0][1]-r[0][0] >= .2*RATE]
        rows, valid = self._run(lambda audio: self.native._embeddings(self.model, audio, [ranges[i] for i in wide], lambda: None)) if wide else (np.zeros((0, 512)), [])
        return rows, [wide[i] for i in valid]
