"""Stands in for the synthesizer: a tone per line instead of a model on the video card."""
import json
from pathlib import Path
from unittest.mock import patch
from plugins.scene_studio.studio import pipeline as p,worker_runner


class Speech:
    def __init__(self,seconds=lambda job:.8,short=None,original=worker_runner.run):
        self.seconds,self.short,self.runs,self.original=seconds,short,[],original

    def run(self,script,folder,log,extra=(),timeout=600):
        if script!='speech_worker.py':return self.original(script,folder,log,extra,timeout)
        plan=json.loads((Path(folder)/'dub'/'jobs.json').read_text(encoding='utf-8'))
        fresh=[job for job in plan['jobs'] if not Path(job['raw']).is_file()]
        self.runs.append([job['text'] for job in fresh])
        for i,job in enumerate(fresh,1):
            p.check_cancelled()
            self.tone(job['raw'],self.seconds(job))
            log(f'Озвучка: готово {i}/{len(fresh)} новых реплик')
        for job in plan['jobs']:
            if self.short and p.ff.speech_length(job['raw'])>plan['tempo']*job['target']:self.tone(job['short'],self.short(job))

    @staticmethod
    def tone(path,seconds):
        p.ff._run([p.ff.FFMPEG,'-y','-v','error','-f','lavfi','-i',f'sine=frequency=880:duration={seconds}',str(path)])

    def patch(self):return patch.object(worker_runner,'run',self.run)
