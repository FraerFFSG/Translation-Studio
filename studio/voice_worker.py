"""Extract clean references and editable per-line speaker/overlap annotations."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))


def exclusive_turns(turns,speaker):
    clean=[]
    for start,end,label in turns:
        if label!=speaker:continue
        spans=[(start,end)]
        for other_start,other_end,other in turns:
            if other==speaker:continue
            spans=[piece for a,b in spans for piece in ((a,min(b,other_start)),(max(a,other_end),b)) if piece[1]>piece[0]]
        clean.extend((a,b) for a,b in spans if b-a>=.4)
    return clean


def annotate(segment,turns,voices):
    for key in ('speaker','original_voice_sample','overlapping_speakers','voice_assignment_warning'):
        segment.pop(key,None)
    scores={speaker:sum(max(0,min(segment['end'],b)-max(segment['start'],a)) for a,b,s in turns if s==speaker)
            for speaker in voices}
    order=sorted(scores,key=scores.get,reverse=True)
    if not order or scores[order[0]]<=0:
        segment['voice_assignment_warning']='Говорящий не определён; выберите голос вручную.'
        segment.pop('original_voice_sample',None)
        return
    speaker=order[0]
    overlaps=[]
    for i,first in enumerate(order):
        for second in order[i+1:]:
            amount=sum(max(0,min(b,d,segment['end'])-max(a,c,segment['start']))
                       for a,b,s in turns if s==first for c,d,t in turns if t==second)
            if amount>.08:overlaps.extend([first,second])
    segment.update(speaker=speaker,original_voice_sample=voices[speaker]['sample'],
                   overlapping_speakers=sorted(set(overlaps)))
    alternatives=[s for s in order[1:] if scores[s]>.15]
    segment['voice_assignment_warning']=('Наложение голосов: выберите голос реплики.' if overlaps else
                                         'Говорящий меняется внутри реплики: проверьте назначение.' if alternatives else '')


def split_on_speakers(segment,turns):
    words=segment.get('words',[])
    if len(words)<2:return [segment]
    groups=[]
    for word in words:
        scores={s:sum(max(0,min(word['end'],b)-max(word['start'],a)) for a,b,t in turns if t==s) for _,_,s in turns}
        speaker=max(scores,key=scores.get) if scores else None
        if groups and (speaker==groups[-1][0] or speaker is None):groups[-1][1].append(word)
        else:groups.append([speaker,[word]])
    # A single short word is not sufficient evidence for a speaker change.
    i=1
    while i<len(groups):
        if groups[i][1][-1]['end']-groups[i][1][0]['start']<.45:
            groups[i-1][1].extend(groups.pop(i)[1])
        else:i+=1
    if len(groups)<2:return [segment]
    bounds=[segment['start']]+[(a[1][-1]['end']+b[1][0]['start'])/2 for a,b in zip(groups,groups[1:])]+[segment['end']]
    return [dict(segment,start=round(bounds[i],3),end=round(bounds[i+1],3),words=words,
                 text=''.join(w['word'] for w in words).strip(),speaker_split=True) for i,(_,words) in enumerate(groups)]


def reference_quality(audio,rate):
    import numpy as np
    if not len(audio):return dict(score=0,clipping=0,activity=0,quality='нет речи')
    rms=float(np.sqrt(np.mean(audio**2)))
    clipping=float(np.mean(abs(audio)>.98))
    activity=float(np.mean(abs(audio)>.01))
    duration=len(audio)/rate
    score=max(0,min(1,rms/.08))*(1-min(1,clipping*100))*min(1,activity/.3)
    quality='короткий образец' if duration<3 else 'проверьте тишину/шум' if activity<.15 else 'перегрузка' if clipping>.005 else 'чистая речь'
    return dict(score=round(score,3),rms=round(rms,4),clipping=round(clipping,4),activity=round(activity,3),quality=quality)


def clean_spans(spans,crowd):
    """Leave out the moments when several people talk at once."""
    result=[]
    for start,end in spans:
        a,b=int(start*16000/270),int(end*16000/270)
        busy=crowd[a:b]>1.4
        edges=[-1,*[i for i,x in enumerate(busy) if x],len(busy)]
        result.extend((start+(i+1)*270/16000,start+j*270/16000) for i,j in zip(edges,edges[1:]) if (j-i-1)*270/16000>=.4)
    return result


def write_sample(original,sr,spans,target):
    """Up to 12 seconds of the best speech of one person. Returns its description or None when there is too little."""
    import numpy as np
    import soundfile as sf
    spans=sorted(spans,key=lambda span:reference_quality(original[int(span[0]*sr):int(span[1]*sr)],sr)['score']*min(6,span[1]-span[0]),reverse=True)
    pieces,chosen,length=[],[],0
    for start,end in spans:
        end=min(end,start+12-length)
        if end-start<.25:break
        piece=original[max(0,int(start*sr)):int(end*sr)].copy()
        fade=min(len(piece)//2,int(sr*.005))
        if fade:
            piece[:fade]*=np.linspace(0,1,fade)
            piece[-fade:]*=np.linspace(1,0,fade)
        pieces.append(piece)
        chosen.append([round(start,3),round(end,3)])
        length+=end-start
        if length>=12:break
    if length<1:return None
    joined=np.concatenate(pieces)
    metrics=reference_quality(joined,sr)
    peak=float(abs(joined).max())
    if peak>0:joined*=min(2,.9/peak)
    sf.write(target,joined,sr,subtype='PCM_16')
    return {'sample':str(target),'duration':round(length,2),'source_intervals':chosen,**metrics}


def rebuild_samples(m,log):
    """A voice the user has given other lines must sound like those lines, not like the ones it was first cut from."""
    import soundfile as sf
    from plugins.scene_studio.studio import editor,pipeline as p,soundtrack,speakers
    automatic=m.data.get('voices',{})
    lines=[(editor.voice_of(scene,g),g['start'],g['end']) for scene in m.data['scenes'] for g in scene.get('segments',[])]
    used={voice for voice,_,_ in lines}
    original=None
    for voice,info in automatic.items():
        if voice not in used:continue
        wrong=total=0
        for a,b in info.get('source_intervals',[]):
            total+=b-a
            wrong+=sum(max(0,min(b,end)-max(a,start)) for who,start,end in lines if who!=voice)
        if info.get('sample') and Path(info['sample']).is_file() and wrong<=.3*total:continue
        name=p.available_voices(m)[voice]['name']
        if original is None:
            tmp=m.folder/'voice_tmp';tmp.mkdir(exist_ok=True)
            original,sr=soundtrack.clean_voice(m,24000,tmp)
        (m.folder/'voices').mkdir(exist_ok=True)
        found=write_sample(original,sr,[(a,b) for who,a,b in lines if who==voice],m.folder/'voices'/f'{voice}.wav')
        if not found:
            log(f'{name}: меньше секунды речи, поэтому его реплики прозвучат ближайшим подходящим голосом.')
            continue
        info.update(found)
        info['kind']=speakers.kind(speakers.pitch(sf.read(found['sample'],dtype='float32')[0],sr))
        for scene in m.data['scenes']:
            for g in scene.get('segments',[]):
                if g.get('speaker')==voice:g['original_voice_sample']=found['sample']
        log(f'{name}: образец голоса взят из его реплик, {found["duration"]:.1f} с.')
    m.save()


def main(folder,count_override=None):
    import numpy as np
    import soundfile as sf
    from plugins.scene_studio.studio import pipeline as p,soundtrack,speakers
    from plugins.scene_studio.studio.fast_assets import ensure_native_assets
    from plugins.scene_studio.studio.worker_runner import log
    m=p.Manifest(folder)
    ensure_native_assets('voices',log)
    log('Снимаю отпечаток голоса с каждой реплики…')
    audio,rate=sf.read(m.data['audio'],dtype='float32')
    if rate!=16000:raise RuntimeError('Для анализа голосов требуется аудио 16 кГц.')
    lines=[(scene,g) for scene in m.data['scenes'] for g in scene.get('segments',[])]
    if not lines:raise RuntimeError('В видео не найдено речи.')
    key=lambda j:f'SPEAKER_{j+1:02d}'
    number=lambda voice:int(voice[8:])-1 if str(voice or '').startswith('SPEAKER_') and voice[8:].isdigit() else -1
    def around(i):  # a little air, but nothing of the neighbours
        g=lines[i][1]
        before=lines[i-1][1]['end'] if i else 0
        after=lines[i+1][1]['start'] if i+1<len(lines) else len(audio)/rate
        return max(g['start']-.15,min(before,g['start'])),min(g['end']+.15,max(after,g['end']))
    hear=lambda a,b:speakers.pitch(audio[int(a*rate):int(b*rate)])
    with speakers.VoicePrints(audio) as listener:
        crowd=listener.crowd()
        prints,known=listener.prints([around(i) for i in range(len(lines))])
        if not known:raise RuntimeError('В исходном аудио не найдено подходящей речи. Назначьте образец голоса вручную.')
        place={line:i for i,line in enumerate(known)}
        chosen=[lines[i][1] for i in known]
        told=lambda g:number(g.get('voice_override') or (g.get('speaker') if g.get('voice_checked') else ''))
        fixed={i:told(g) for i,g in enumerate(chosen) if told(g)>=0}
        former={i:number(g.get('speaker')) for i,g in enumerate(chosen) if number(g.get('speaker'))>=0}
        labels,sure,centres,middles,ids=speakers.recognise(prints,[g['end']-g['start'] for g in chosen],[hear(g['start'],g['end']) for g in chosen],count_override,fixed,former,[g['start'] for g in chosen])
        # Two people inside one line.
        inner=[(i,speakers.pieces(g)) for i,(_,g) in enumerate(lines)]
        inner=[(i,groups) for i,groups in inner if len(groups)>1 and i in place and place[i] not in fixed]
        spans=[(group[0]['start'],group[-1]['end']) for _,groups in inner for group in groups]
        parts,ok=listener.prints(spans)
    count=len(ids)
    log(f'Разных голосов в видео: {count}.'+(' Столько вы указали.' if count_override==count else ''))
    changes={}
    if ok:
        unit=parts/(np.linalg.norm(parts,axis=1,keepdims=True)+1e-9)
        rating=speakers.scores(unit,[hear(*spans[i]) for i in ok],centres,middles)
        ordered=np.sort(rating,axis=1)
        verdict={n:(int(ids[r.argmax()]),float(o[-1]-o[-2]) if count>1 else 1.) for n,r,o in zip(ok,rating,ordered)}
        at=0
        for i,groups in inner:
            found=[verdict.get(at+n,(int(labels[place[i]]),0.)) for n in range(len(groups))]
            at+=len(groups)
            cut=speakers.split(lines[i][1],groups,[v for v,_ in found],[c for _,c in found])
            if len(cut)>1:
                owners=[]
                for part in cut:
                    inside=[f for f,group in zip(found,groups) if part['start']<=(group[0]['start']+group[-1]['end'])/2<=part['end']]
                    owners.append(max(inside,key=lambda f:f[1]) if inside else (int(labels[place[i]]),0.))
                changes[i]=list(zip(cut,owners))
    out=m.folder/'voices'
    out.mkdir(exist_ok=True)
    tmp=m.folder/'voice_tmp'
    tmp.mkdir(exist_ok=True)
    turns,doubtful,result,serial=[],0,{},0
    for scene in m.data['scenes']:
        fresh=[]
        for g in scene.get('segments',[]):
            i,serial=serial,serial+1
            for name in ('speaker','original_voice_sample','overlapping_speakers','voice_assignment_warning','suggested_speaker_parts'):g.pop(name,None)
            if i in changes and not any(scene.get('ru',[])):
                for part,(who,certain) in changes[i]:
                    part['speaker']=key(who)
                    fresh.append(part)
                    result.setdefault(who,[]).append((certain,part))
                continue
            fresh.append(g)
            if i not in place:
                g['voice_assignment_warning']='Реплика слишком короткая: проверьте, кто говорит.'
                near=min(place,key=lambda j:abs(lines[j][1]['start']-g['start']))
                g['speaker']=key(int(labels[place[near]]))
                continue
            who,certain=int(labels[place[i]]),float(sure[place[i]])
            g['speaker']=key(who)
            if g.get('voice_override')==key(who):g.update(voice_override='',voice_checked=True)  # remembered for the next analysis
            together=float((crowd[int(g['start']*16000/270):int(g['end']*16000/270)]>1.4).sum())*270/16000
            if i in changes:g['voice_assignment_warning']='Похоже, в этой реплике говорят двое.'
            elif together>max(.35,.4*(g['end']-g['start'])):g['voice_assignment_warning']='Голоса звучат одновременно: проверьте, кто говорит.'
            elif certain<(speakers.UNSURE if count<3 else speakers.UNSURE_AMONG_MANY) and count>1:g['voice_assignment_warning']='Голос похож сразу на двоих: проверьте, кто говорит.'
            result.setdefault(who,[]).append((certain,g))
        scene['segments']=fresh
        p.invalidate_dub(m,scene)
    original,sr=soundtrack.clean_voice(m,24000,tmp)  # without music and noise the cloned voice is cleaner
    voices={}
    for j in sorted(int(voice) for voice in ids):
        mine=result.get(j,[])
        turns.extend((g['start'],g['end'],key(j)) for _,g in mine)
        if not mine:continue
        certain=[(g['start'],g['end']) for c,g in mine if c>=speakers.UNSURE and not g.get('voice_assignment_warning')] or [(g['start'],g['end']) for _,g in mine]
        heard=[hear(a,b) for a,b in certain]
        middle=float(np.median([h for h in heard if h>0])) if any(heard) else 0.
        voices[key(j)]={'pitch':round(middle),'kind':speakers.kind(middle),'sample':'',**(write_sample(original,sr,clean_spans(certain,crowd) or certain,out/f'{key(j)}.wav') or {})}
    for voice,name in speakers.aliases({v:info['kind'] for v,info in voices.items()}).items():voices[voice]['name']=name
    for voice,info in m.data.get('voices',{}).items():  # people the user has added stay, even before they get lines
        if voice not in voices and info.get('added'):voices[voice]=info
    for scene in m.data['scenes']:
        for g in scene.get('segments',[]):
            sample=voices.get(g.get('speaker'),{}).get('sample')
            if sample:g['original_voice_sample']=sample
            doubtful+=bool(g.get('voice_assignment_warning'))
    if not any(v.get('sample') for v in voices.values()):raise RuntimeError('Не удалось извлечь чистые образцы. Загрузите образцы вручную.')
    m.data['voices']=voices
    m.data['speaker_count']=len(voices)
    m.data['speaker_turns']=sorted(turns)
    m.mark('original_voices',speakers=len(voices))
    names=p.available_voices(m)
    for voice,info in voices.items():
        log(f'{names[voice]["name"]}: реплик {sum(g.get("speaker")==voice for s in m.data["scenes"] for g in s.get("segments",[]))}, образец {info.get("duration",0):.1f} с.')
    log(f'Голоса готовы: {len(voices)}.'+(f' Реплик под вопросом: {doubtful}, они отмечены в таблице.' if doubtful else ''))


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8',errors='replace')
    try:main(Path(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else None)
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
