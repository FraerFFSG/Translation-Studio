"""Faster Whisper with optional selective large-v3 review of uncertain spans."""
import argparse
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from plugins.scene_studio.studio import pipeline as p
from plugins.scene_studio.studio.acceleration import FasterTranscriber
from plugins.scene_studio.studio.worker_runner import log


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('folder')
    parser.add_argument('--size',default='medium')
    parser.add_argument('--review',action='store_true')
    parser.add_argument('--max-review',type=int,default=0)
    args=parser.parse_args()
    m=p.Manifest(args.folder)
    model=None
    started=time.monotonic()
    try:
        if not args.review:
            model=FasterTranscriber(args.size,log)
            p.stage_transcribe(m,model,log)
            m.data['asr_engine']='faster-whisper INT8/FP16'
            m.data['asr_metrics']=dict(seconds=round(time.monotonic()-started,2),size=args.size,lines=len(m.data['segments']))
            m.save()
        else:
            if any(any(s.get('ru',[])) for s in m.data['scenes']):
                raise RuntimeError('Уточните речь перед переводом: существующий текст защищён от перезаписи.')
            uncertain=[s for s in m.data.get('segments',[]) if s.get('needs_review') and not s.get('asr_review')]
            uncertain.sort(key=lambda s:s.get('avg_logprob',0))
            if args.max_review:uncertain=uncertain[:args.max_review]
            if not uncertain:log('Сомнительных реплик нет; повторная загрузка модели не требуется.');return
            model=FasterTranscriber('large-v3',log)
            tmp=m.folder/'voice_tmp'
            tmp.mkdir(exist_ok=True)
            for i,segment in enumerate(uncertain):
                log(f'Уточнение речи {i+1}/{len(uncertain)}: {segment["start"]:.1f}–{segment["end"]:.1f} с.')
                clip=p.ff.cut_audio(m.data['audio'],segment['start'],segment['end']-segment['start'],tmp/'asr_review.wav',rate=16000)
                _,found=model.transcribe(clip,language=m.data.get('language'))
                if not found:continue
                proposal=' '.join(s['text'] for s in found)
                confidence=sum(s.get('avg_logprob',-10) for s in found)/len(found)
                segment['asr_review']=dict(text=proposal,avg_logprob=confidence)
                if confidence>segment.get('avg_logprob',-10):
                    segment['previous_text']=segment['text']
                    segment['text']=proposal
                    segment['words']=[dict(w,start=w['start']+segment['start'],end=w['end']+segment['start']) for s in found for w in s.get('words',[])]
                    segment['needs_review']=any(s.get('needs_review') for s in found)
                    segment['asr_model']='faster-whisper large-v3 review'
                m.save()
            if m.data['scenes']:
                from plugins.scene_studio.studio.voice_worker import split_on_speakers,annotate
                for scene in m.data['scenes']:
                    segments=[s for s in m.data['segments'] if scene['start']<=(s['start']+s['end'])/2<scene['end']]
                    if m.data.get('voices'):
                        segments=[part for s in segments for part in split_on_speakers(s,m.data.get('speaker_turns',[]))]
                        for segment in segments:annotate(segment,m.data.get('speaker_turns',[]),m.data['voices'])
                    scene['segments']=segments
            m.mark('asr_review',reviewed=len(uncertain))
    finally:
        if model is not None:model.unload()


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8',errors='replace')
    try:main()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
