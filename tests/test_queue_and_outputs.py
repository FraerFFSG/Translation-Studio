"""The hang that needed a second click, intermediate files in outputs, batched speech and the single editing table."""
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from shared.utils.process_locks import acquire_main_GPU_ressources,set_main_generation_running
from plugins.scene_studio import plugin as ui
from plugins.scene_studio.studio import pipeline as p,progress


def tone(path,seconds=1):
    p.ff._run([p.ff.FFMPEG,'-y','-v','error','-f','lavfi','-i',f'sine=frequency=440:duration={seconds}',str(path)])
    return Path(path)


def project(folder,texts=('Привет','Пока'),slot=1.):
    folder=Path(folder)
    count=len(texts)
    source=folder/'source.mp4'
    p.ff._run([p.ff.FFMPEG,'-y','-v','error','-f','lavfi','-i',f'color=blue:s=96x64:r=10:d={count*slot}',
               '-f','lavfi','-i',f'sine=duration={count*slot}','-c:v','libx264','-c:a','aac',str(source)])
    voice=tone(folder/'voice.wav',2)
    m=p.Manifest(folder)
    m.data.update(source=str(source),video=str(source),probe=p.ff.probe(source),voices={'A':dict(name='Анна',sample=str(voice))},scenes=[
        dict(id=1,start=0.,end=count*slot,length=count*slot,ru=list(texts),ru_done=True,segments=[
            dict(start=i*slot,end=(i+1)*slot,text=f'Line {i}',speaker='A',original_voice_sample=str(voice)) for i in range(count)])])
    m.mark('original_voices')
    return m


class Queue:
    """WanGP's queue: takes the GPU for each batch and writes every result into outputs."""
    def __init__(self,outputs,state=None,seconds=lambda settings:.8):
        self.outputs,self.seconds,self.batches=Path(outputs),seconds,[]
        self.state=state if state is not None else {'gen':{}}
        self._session=SimpleNamespace(_state=self.state)
        self.state['gen'].update(audio_file_list=['other.wav'],audio_file_settings_list=[{}])

    def submit_manifest(self,settings,callbacks):
        self.batches.append(settings)
        done=threading.Event()
        def work():
            set_main_generation_running(self.state,True)
            acquired=acquire_main_GPU_ressources(self.state)
            for i,item in enumerate(settings if acquired else []):
                path=tone(self.outputs/f'{len(self.batches)}_{i}.wav',self.seconds(item))
                self.state['gen']['audio_file_list'].append(str(path))
                self.state['gen']['audio_file_settings_list'].append(item)
                callbacks.on_output({'client_id':item['client_id'],'path':str(path)})
            self.state['gen'].pop('process_status',None)
            set_main_generation_running(self.state,False)
            done.set()
        threading.Thread(target=work,daemon=True).start()
        def result():
            if not done.wait(25):raise RuntimeError('DEADLOCK')
            return SimpleNamespace(success=True,errors=[],generated_files=[])
        return SimpleNamespace(result=result,cancel=lambda:self.state['gen'].update(abort=True),done=False,webui_client_ids=())


class QueueAndOutputsTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.folder=self.root/'project';self.folder.mkdir()
        self.outputs=self.root/'outputs';self.outputs.mkdir()
        timing=patch.object(progress,'TIMING_PATH',self.root/'timing.json')  # fake speeds must not teach the real estimates
        timing.start();self.addCleanup(timing.stop)
        delay=patch.object(p,'DISCARD_DELAY',0);delay.start();self.addCleanup(delay.stop)

    def tearDown(self):
        p.CANCEL.clear()
        self.tmp.cleanup()

    def test_one_click_finishes_and_only_the_film_stays_in_outputs(self):
        m=project(self.folder)
        state={'gen':{}}
        app=ui.SceneStudioPlugin()
        app.api_session=queue=Queue(self.outputs,state)
        with patch.object(p,'project_dir_for',return_value=self.folder),patch.object(p,'OUTPUTS_DIR',self.outputs):
            final=list(app.run_dub('v.mp4',['S01'],'',state))[-1]
        self.assertIn('Готовый фильм',final[2])
        self.assertEqual([f.suffix for f in self.outputs.iterdir()],['.mp4'])
        with patch.object(p,'project_dir_for',return_value=self.folder),patch.object(p,'OUTPUTS_DIR',self.outputs):
            again=p.Manifest(self.folder)
            list(app.run_dub('v.mp4',['S01'],'',state))
        self.assertEqual(len(list(self.outputs.iterdir())),1,'an unchanged film must not be duplicated')
        self.assertEqual(state['gen']['audio_file_list'],['other.wav'])
        self.assertEqual(len(state['gen']['audio_file_settings_list']),1)
        self.assertEqual(len(queue.batches),1)
        self.assertIsNone(state['gen'].get('process_status'))

    def test_second_click_does_not_touch_the_running_task(self):
        app=ui.SceneStudioPlugin()
        with ui.gr.Blocks() as blocks:
            app.state=ui.gr.State({})
            app.create_ui()
        tasks=[f.fn for f in blocks.fns.values() if getattr(f.fn,'__name__','')=='wrapped']
        p.WORK_LOCK.acquire()
        try:
            with patch.object(ui,'release_GPU_ressources') as release,patch.object(ui,'acquire_GPU_ressources') as acquire,patch.object(ui.gr,'Info') as info:
                for fn in tasks:
                    self.assertEqual(len(list(fn(*[None]*12))),1)
                self.assertEqual(info.call_count,len(tasks))
                release.assert_not_called();acquire.assert_not_called()
        finally:p.WORK_LOCK.release()

    def test_batches_map_every_file_to_its_line(self):
        texts=[f'Реплика номер {i}' for i in range(14)]
        m=project(self.folder,texts,slot=.5)
        queue=Queue(self.outputs,seconds=lambda item:.2+.01*int(item['prompt'].split()[-1]))
        p.stage_voice(m,queue,[1],lambda _:None)
        self.assertEqual([len(b) for b in queue.batches],[12,2])
        for i,entry in enumerate(m.data['scenes'][0]['speech_lines'].values()):
            self.assertEqual(entry['spoken_text'],texts[i])
            self.assertAlmostEqual(p.ff.audio_duration(entry['raw']),.2+.01*i,delta=.003)
        self.assertEqual(list(self.outputs.iterdir()),[])
        self.assertAlmostEqual(p.ff.audio_duration(m.data['scenes'][0]['dub_audio']),7,delta=.01)

    def test_long_line_is_spoken_faster_and_marked_when_still_long(self):
        m=project(self.folder,['Очень длинная реплика'])
        queue=Queue(self.outputs,seconds=lambda item:2 if 'speaking_rate' in item['custom_settings'] else 3)
        p.stage_voice(m,queue,[1],lambda _:None)
        self.assertEqual(queue.batches[1][0]['custom_settings']['speaking_rate'],'very_fast')
        entry=next(iter(m.data['scenes'][0]['speech_lines'].values()))
        self.assertIn('_fast',entry['raw'])
        self.assertIn('сократите',p.editor_rows(m)[0][5])

    def test_cancel_keeps_finished_lines(self):
        m=project(self.folder,[f'Слово {i}' for i in range(13)],slot=.5)
        seen=[]
        def log(message):
            p.check_cancelled()
            if 'готово' in message:
                seen.append(message)
                if len(seen)==3:p.CANCEL.set()
        queue=Queue(self.outputs,seconds=lambda _:.3)
        with self.assertRaises(p.TaskCancelled):p.stage_voice(m,queue,[1],log)
        p.CANCEL.clear()
        kept=len(list((self.folder/'dub').glob('raw_*.wav')))
        self.assertGreaterEqual(kept,3)
        p.stage_voice(m,queue,[1],lambda _:None)
        self.assertEqual(sum(map(len,queue.batches)),12+13-kept)

    def test_intermediate_file_stays_a_moment_for_wangp_page(self):
        (self.folder/'dub').mkdir();sound=tone(self.outputs/'a.wav',.2)
        with patch.object(p,'DISCARD_DELAY',.4):
            p.take_file(SimpleNamespace(),sound,self.folder/'dub'/'raw.wav')
            self.assertTrue(sound.exists() and (self.folder/'dub'/'raw.wav').exists())
            time.sleep(1)
        self.assertFalse(sound.exists())

    def test_table_edits_one_line_and_rejects_a_foreign_table(self):
        m=project(self.folder)
        rows=p.editor_rows(m)
        self.assertEqual(rows[0][2:5],['Анна','Line 0','Привет'])
        rows[1][4]='До свидания'
        self.assertEqual(p.save_editor_rows(m,list(reversed(rows))),1)
        self.assertEqual(m.data['scenes'][0]['ru'],['Привет','До свидания'])
        rows[0][3]='Another film'
        with self.assertRaises(ValueError):p.save_editor_rows(m,rows)
        self.assertEqual(p.line_key(rows[1][0]),'1:2')

    def test_line_without_speaker_takes_the_neighbour_voice(self):
        m=project(self.folder)
        for key in ('speaker','original_voice_sample'):m.data['scenes'][0]['segments'][1].pop(key)
        p.stage_voice(m,Queue(self.outputs),[1],lambda _:None)
        self.assertIn('соседней',p.editor_rows(m)[1][5])

    def test_film_keeps_source_resolution_and_can_ignore_old_lipsync(self):
        m=project(self.folder)
        small=self.folder/'small.mp4'
        p.ff._run([p.ff.FFMPEG,'-y','-v','error','-i',m.data['source'],'-vf','scale=48:32',str(small)])
        m.data['video']=str(small)
        scene=m.data['scenes'][0]
        scene.update(end=1.,dubbed_clip=str(small))
        with patch.object(p,'OUTPUTS_DIR',self.outputs),patch.object(p.ff,'render_film',wraps=p.ff.render_film) as render:
            p.stage_assemble(m,lambda _:None,use_lipsync=False)
        self.assertEqual(p.ff.probe(m.data['assembled'])['width'],96)
        self.assertEqual(render.call_args.args[0],m.data['source'])
        self.assertEqual([x[2] for x in render.call_args.args[1]],[None])


if __name__=='__main__':unittest.main()
