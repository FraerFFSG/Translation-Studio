"""Real RTX test; preserve the user's project and use a durable separate copy."""
import argparse
import json
import shutil
import subprocess
import sys
import time
import threading
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from plugins.scene_studio.studio import pipeline as p
from plugins.scene_studio.studio.worker_runner import run
from plugins.scene_studio.studio.diagnostics import record,CALL_ID


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--stage',default='all',choices=['all','prepare','asr','translate','voice','preview','lipsync','assemble'])
    parser.add_argument('--translator',default='nllb',choices=['nllb','qwen3'])
    parser.add_argument('--review-asr',action='store_true')
    args=parser.parse_args()
    folder=Path(args.output).resolve()
    folder.mkdir(parents=True,exist_ok=True)
    source=folder/'input.mp4'
    if not source.exists():shutil.copyfile(args.source,source)
    m=p.Manifest(folder)
    m.data.setdefault('pronunciation',{'LTE':'эл ти и','5G':'пять джи'})
    m.save()
    CALL_ID.set('accelerated-cycle')
    target=folder/'verification.json'
    report=json.loads(target.read_text(encoding='utf-8')) if target.exists() else {}
    gpu=report.setdefault('gpu',dict(name='RTX 3060',max_memory_mib=0,max_utilization=0))
    def monitor():
        while True:
            try:
                values=subprocess.run(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,creationflags=p.ff.NO_WINDOW,timeout=10).stdout.splitlines()[0].split(',')
                gpu['max_memory_mib']=max(gpu['max_memory_mib'],int(values[0]))
                gpu['max_utilization']=max(gpu['max_utilization'],int(values[1]))
            except Exception:pass
            time.sleep(2)
    threading.Thread(target=monitor,daemon=True).start()
    report['source']=dict(path=str(source),**p.ff.probe(source))
    def log(message):
        print(time.strftime('%H:%M:%S'),message,flush=True)
        record('accelerated_cycle','progress',project=str(folder),message=message)
    def save():target.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    def stage(name,fn):
        started=time.monotonic()
        log('BEGIN '+name)
        try:fn()
        except Exception as exc:
            report[name]=dict(success=False,seconds=round(time.monotonic()-started,2),error=str(exc));save();raise
        report[name]=dict(success=True,seconds=round(time.monotonic()-started,2));save();log('DONE '+name)
    def worker(script,*extra):
        run(script,folder,log,extra=extra,timeout=900)
        m.data=p.Manifest(folder).data
    if args.stage in ('all','asr','prepare'):
        if not m.done('normalize'):stage('normalize',lambda:p.stage_normalize(m,str(source),log))
        if args.stage=='prepare':save();return
        if not m.done('transcribe'):stage('asr',lambda:worker('asr_worker.py','--size','medium'))
        if m.data.get('asr_metrics') and 'asr' not in report:
            report['asr']=dict(success=True,**m.data['asr_metrics']);save()
        if args.review_asr and not m.done('asr_review'):stage('asr_review',lambda:worker('asr_worker.py','--review','--max-review','4'))
        if not m.done('scenes'):stage('scenes',lambda:p.stage_scenes(m,.35,log))
        if not m.done('people'):
            stage('people',lambda:p.run_people_worker(folder,log));m.data=p.Manifest(folder).data
        if not m.done('original_voices'):stage('original_voices',lambda:p.stage_original_voices(m,log,2))
    ids=[s['id'] for s in m.data['scenes'] if s.get('segments')]
    if args.stage in ('all','translate'):
        if not all(s.get('ru_done') for s in m.data['scenes'] if s['id'] in ids):
            stage('translate',lambda:worker('translation_worker.py','--model',args.translator,'--scenes',','.join(map(str,ids))))
    if args.stage in ('all','voice'):
        from shared.api import WanGPSession
        session=WanGPSession(root=p.WGP_ROOT,output_dir=folder/'generated')
        try:stage('voice',lambda:p.stage_voice(m,session,ids,log))
        finally:session.close()
        p.stage_assemble(m,log)
        shutil.copyfile(m.data['assembled'],folder/'dub_without_lipsync.mp4')
    if args.stage in ('all','preview'):
        stage('preview',lambda:worker('fast_worker.py','--benchmark-seconds','7','--scenes',str(ids[0])))
    if args.stage in ('all','lipsync'):
        stage('lipsync',lambda:p.stage_fast_lipsync(m,ids,log))
    if args.stage in ('all','lipsync','assemble'):
        stage('assemble',lambda:p.stage_assemble(m,log))
        info=p.ff.probe(m.data['assembled'])
        assert abs(info['duration']-report['source']['duration'])<.2,info
        assert info['has_audio'],info
        assert info['width']==report['source']['width'] and info['height']==report['source']['height'],info
        def decode():
            result=subprocess.run([p.ff.FFMPEG,'-v','error','-i',m.data['assembled'],'-f','null','-'],capture_output=True,text=True)
            if result.returncode or result.stderr.strip():raise RuntimeError(result.stderr[-2000:])
        stage('decode',decode)
        report['final']=dict(path=m.data['assembled'],**info)
        report['scenes']=[dict(id=s['id'],lines=len(s.get('segments',[])),voice_cache=s.get('voice_cache_stats'),lipsync=s.get('fast_lipsync')) for s in m.data['scenes']]
        report['voices']=m.data.get('voices',{})
        report['asr_uncertain']=sum(bool(s.get('needs_review')) for s in m.data.get('segments',[]))
        report['asr_reviewed']=sum(bool(s.get('asr_review')) for s in m.data.get('segments',[]))
        save()
        p.clean_temp(folder)
        p.bind_source(folder,source)
        log('FULL_CYCLE_OK '+m.data['assembled'])


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8',errors='replace')
    main()
