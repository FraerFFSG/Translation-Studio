"""Resumable real-GPU verification of a user's complete, unshortened video."""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from plugins.scene_studio.studio import pipeline as p
from plugins.scene_studio.studio.models import Transcriber,FastTranslator,VisionLanguage
from plugins.scene_studio.studio.diagnostics import record,CALL_ID


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--stage',default='all',choices=['all','translate','voice','lipsync','assemble'])
    parser.add_argument('--translator',default='qwen',choices=['qwen','fast'])
    parser.add_argument('--retranslate',action='store_true')
    parser.add_argument('--review-file')
    parser.add_argument('--lipsync-engine',default='musetalk',choices=['musetalk','infinitetalk'])
    args=parser.parse_args()
    folder=Path(args.output).resolve()
    folder.mkdir(parents=True,exist_ok=True)
    CALL_ID.set('full-cycle-119')
    m=p.Manifest(folder)
    report_path=folder/'verification.json'
    report=json.loads(report_path.read_text(encoding='utf-8')) if report_path.exists() else {}
    def log(message):
        print(time.strftime('%H:%M:%S'),message,flush=True)
        record('full_cycle','progress',project=str(folder),message=message)
    def save():
        report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    def stage(name,fn):
        started=time.monotonic()
        log('BEGIN '+name)
        try:
            fn()
        except Exception as exc:
            report[name]={'success':False,'error':str(exc),'seconds':round(time.monotonic()-started,2)}
            save()
            raise
        report[name]={'success':True,'seconds':round(time.monotonic()-started,2)}
        save()
        log('DONE '+name)
    source=folder/'input_119s.mp4'
    if not source.exists():
        shutil.copyfile(args.source,source)
    info=p.ff.probe(source)
    log(f'SOURCE {source}: {info}')
    report['source']=dict(path=str(source),**info)
    save()
    if args.stage=='all':
        stage('normalize',lambda:p.stage_normalize(m,str(source),log))
        if not m.done('transcribe'):
            def transcribe():
                model=Transcriber('medium')
                try:p.stage_transcribe(m,model,log)
                finally:model.unload()
            stage('transcribe',transcribe)
        stage('scenes',lambda:p.stage_scenes(m,.35,log))
        if not m.done('people'):
            stage('people',lambda:p.run_people_worker(folder,log))
            m=p.Manifest(folder)
    ids=[s['id'] for s in m.data['scenes'] if s.get('segments')]
    if args.review_file:
        reviewed=json.loads(Path(args.review_file).read_text(encoding='utf-8'))
        rows=p.translation_rows(m)
        if len(reviewed)!=len(rows):raise ValueError('Review line count differs from subtitle line count')
        for row,value in zip(rows,reviewed):row[-1]=value
        count=p.save_translation(m,rows,p.translation_revision(m))
        report['translation_review']={'changed_scenes':count,'file':str(Path(args.review_file).resolve()),
                                     'asr_uncertainties':['13–23s: object/possessive unclear in ASR','57–67s: Green/Matt names unclear in ASR']}
        (folder/'translation_review.json').write_text(json.dumps(p.translation_rows(m),ensure_ascii=False,indent=2),encoding='utf-8')
        save()
    if args.stage in ('all','translate'):
        if args.retranslate:
            for scene in m.data['scenes']:
                scene.pop('ru_done',None)
                scene.pop('ru',None)
                scene.pop('lipsync_windows',None)
                scene.pop('dubbed_clip',None)
            m.save()
        def translate():
            if ids and all(scene.get('ru_done') for scene in m.data['scenes'] if scene['id'] in ids):
                log('Перевод уже сохранён: загрузка модели не требуется.')
                return
            translator=None
            try:
                try:
                    translator=FastTranslator() if args.translator=='fast' else VisionLanguage()
                    p.stage_translate(m,translator,ids,log)
                except Exception as exc:
                    log(f'Fast translator fallback: {exc}')
                    if translator is not None:translator.unload()
                    translator=None
                    translator=VisionLanguage()
                    p.stage_translate(m,translator,ids,log)
            finally:
                if translator is not None:translator.unload()
        stage('translate',translate)
        (folder/'translation_review.json').write_text(json.dumps(p.translation_rows(m),ensure_ascii=False,indent=2),encoding='utf-8')
    if args.stage in ('all','voice','lipsync'):
        from shared.api import WanGPSession
        generated=folder/'generated'
        generated.mkdir(exist_ok=True)
        session=WanGPSession(root=p.WGP_ROOT,output_dir=generated) if args.stage in ('all','voice') or args.lipsync_engine=='infinitetalk' else None
        try:
            if args.stage in ('all','voice'):
                stage('voice',lambda:p.stage_voice(m,session,ids,log))
                # Keep a playable full-length dub even while lip sync is running.
                p.stage_assemble(m,log)
                shutil.copyfile(m.data['assembled'],folder/'dub_without_lipsync.mp4')
            if args.stage in ('all','lipsync'):
                stage('lipsync',lambda:p.stage_fast_lipsync(m,ids,log) if args.lipsync_engine=='musetalk' else p.stage_lipsync(m,session,ids,'360p (640×368)',12,log))
        finally:
            if session is not None:session.close()
    if args.stage in ('all','lipsync','assemble'):
        stage('assemble',lambda:p.stage_assemble(m,log))
        final_info=p.ff.probe(m.data['assembled'])
        if abs(final_info['duration']-info['duration'])>.2:
            raise RuntimeError(f'Final duration drift: {final_info}')
        if not final_info['has_audio']:
            raise RuntimeError('Final video has no audio')
        report['final']=dict(path=m.data['assembled'],**final_info)
        p.clean_temp(folder)
        save()
        log('FULL_CYCLE_OK '+m.data['assembled'])


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8',errors='replace')
    main()
