"""Media/queue regression tests, including audio preservation in the final MP4."""
import sys
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from plugins.scene_studio import plugin as ui
from plugins.scene_studio.studio import pipeline as p
from shared.api_webui import GradioWanGPSession
from plugins.scene_studio.studio.models import parse_json_object,validate_russian_lines


def sample(folder):
    m = p.Manifest(folder)
    source = Path(folder) / 'source.mp4'
    p.ff._run([p.ff.FFMPEG,'-y','-v','error','-f','lavfi','-i','color=blue:s=160x96:r=25:d=2',
               '-f','lavfi','-i','sine=frequency=440:duration=2','-c:v','libx264','-c:a','aac',str(source)])
    m.data.update(source=str(source),video=str(source),probe=p.ff.probe(source),scenes=[
        dict(id=1,start=0.,end=2.,length=2.,segments=[dict(start=0.,end=2.,text='Hello')],ru=['Привет'],ru_done=True)])
    m.save()
    return m


class WorkflowTests(unittest.TestCase):
    def tearDown(self):
        p.CANCEL.clear()

    def test_model_json_and_translation_validation(self):
        self.assertEqual(parse_json_object('```json\n{"people":1,"characters":[]}\n``` trailing {',None)['people'],1)
        with self.assertRaises(RuntimeError):
            validate_russian_lines(['Hello lighthouse keeper'],['Привет, gardien маяка'])
        with self.assertRaises(RuntimeError):
            validate_russian_lines(['Hello friends'],['Hello friends'])
        self.assertEqual(validate_russian_lines(['We are in Olympia'],['Мы в Olympia']),['Мы в Olympia'])

    def test_explicit_standard_voice_can_assemble_without_photo(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as folder:
            m = sample(folder)
            spoken = Path(folder)/'tts.wav'
            p.ff._run([p.ff.FFMPEG,'-y','-v','error','-f','lavfi','-i','sine=frequency=880:duration=2',str(spoken)])
            def submit(settings, callbacks):
                self.assertEqual(settings['audio_prompt_type'], '')
                self.assertNotIn('audio_guide', settings)
                self.assertEqual(settings['custom_settings']['language'], 'ru')
                return SimpleNamespace(result=lambda: SimpleNamespace(success=True,generated_files=[str(spoken)],errors=[]))
            p.stage_voice(m, SimpleNamespace(submit_task=submit), [1], lambda _:None,use_original=False)
            self.assertTrue(Path(m.data['scenes'][0]['dub_audio']).is_file())
            outputs=Path(folder)/'outputs'
            with patch.object(p,'OUTPUTS_DIR',outputs):
                p.stage_assemble(m, lambda _:None)
            output = m.data['assembled']
            self.assertEqual(Path(output).parent,outputs)
            self.assertFalse((m.folder/'final.mp4').exists())
            reopened=p.Manifest(folder)
            self.assertEqual(reopened.data['assembled'],output)
            self.assertEqual(reopened.data['stages']['assemble']['path'],output)
            self.assertTrue(p.ff.probe(output)['has_audio'])
            raw = subprocess.run([p.ff.FFMPEG,'-v','error','-i',output,'-map','0:a','-ar','8000','-ac','1','-f','s16le','pipe:1'],capture_output=True,check=True,creationflags=p.ff.NO_WINDOW)
            values = np.frombuffer(raw.stdout, dtype='<i2')
            peak = np.argmax(abs(np.fft.rfft(values))) * 8000 / len(values)
            self.assertAlmostEqual(peak, 880, delta=10)

    def test_translation_edits_invalidate_old_dub_and_reject_stale_save(self):
        with tempfile.TemporaryDirectory() as folder:
            m = sample(folder)
            m.data['scenes'][0].update(dub_audio='old.wav',dubbed_clip='lip.mp4')
            rows, revision = p.translation_rows(m), p.translation_revision(m)
            rows[0][-1] = 'Здравствуйте'
            self.assertEqual(p.save_translation(m, rows, revision), 1)
            self.assertNotIn('dub_audio',m.data['scenes'][0])
            self.assertNotIn('dubbed_clip',m.data['scenes'][0])
            self.assertIn('Здравствуйте', (Path(folder)/'translation_ru.srt').read_text(encoding='utf-8'))
            with self.assertRaises(ValueError):
                p.save_translation(m, rows, revision)

    def test_scene_cut_does_not_truncate_a_spoken_sentence(self):
        with tempfile.TemporaryDirectory() as folder:
            m=sample(folder)
            m.data['segments']=m.data['scenes'][0]['segments']
            with patch.object(p.ff,'detect_cuts',return_value=[.8,1.5]):
                p.stage_scenes(m,.35,lambda _:None)
            self.assertEqual(len(m.data['scenes']),1)
            self.assertGreaterEqual(m.data['scenes'][0]['end'],2)

    def test_short_voice_line_is_padded_not_artificially_slowed(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as folder:
            source=Path(folder)/'short.wav'
            target=Path(folder)/'fit.wav'
            p.ff._run([p.ff.FFMPEG,'-y','-v','error','-f','lavfi','-i','sine=duration=0.5',str(source)])
            p.ff.atempo_to_fit(source,2,target)
            result=subprocess.run([p.ff.FFMPEG,'-v','error','-i',str(target),'-ar','8000','-ac','1','-f','s16le','pipe:1'],
                                  capture_output=True,check=True,creationflags=p.ff.NO_WINDOW)
            audio=np.frombuffer(result.stdout,dtype='<i2')
            self.assertAlmostEqual(p.ff.audio_duration(target),2,delta=.02)
            self.assertLess(abs(audio[8000:].astype(float)).mean(),1)

    def test_lipsync_keeps_duration_orientation_and_can_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            m=sample(folder)
            m.data['probe'].update(width=96,height=160)
            audio=Path(folder)/'dub.wav'
            p.ff._run([p.ff.FFMPEG,'-y','-v','error','-f','lavfi','-i','sine=duration=2',str(audio)])
            m.data['scenes'][0]['dub_audio']=str(audio)
            calls=[]
            def submit(settings,callbacks):
                calls.append(settings)
                self.assertEqual(settings['resolution'],'368x640')
                self.assertEqual(settings['force_fps'],25)
                self.assertLessEqual(settings['video_length'],81)
                return SimpleNamespace(result=lambda:SimpleNamespace(success=True,generated_files=[m.data['video']],errors=[]))
            session=SimpleNamespace(submit_task=submit)
            p.stage_lipsync(m,session,[1],'360p (640×368)',12,lambda _:None)
            self.assertAlmostEqual(p.ff.probe(m.data['scenes'][0]['dubbed_clip'])['duration'],2,delta=.1)
            count=len(calls)
            p.stage_lipsync(m,session,[1],'360p (640×368)',12,lambda _:None)
            self.assertEqual(len(calls),count)

    def test_refresh_runs_after_the_task_not_after_its_start(self):
        """WanGP's click bridge returns as soon as a job is queued, so the refresh chain would run too early."""
        app = ui.SceneStudioPlugin()
        api = GradioWanGPSession(init_fn=lambda: None)
        with ui.gr.Blocks() as blocks:
            app.state = ui.gr.State({})
            app.create_ui(api)
        tasks = [f for f in blocks.fns.values() if getattr(f.fn,'__name__','')=='wrapped']
        self.assertEqual(len(tasks),9)
        self.assertFalse(any(api._callback_uses_api_session(f.fn) for f in tasks))
        self.assertTrue(all(f.concurrency_limit is None for f in tasks))

    def test_immediate_error_updates_button_and_journal(self):
        app = ui.SceneStudioPlugin()
        with ui.gr.Blocks() as blocks:
            app.state = ui.gr.State({})
            app.create_ui()
        fn = next(f.fn for f in blocks.fns.values() if getattr(f.fn,'__name__','')=='wrapped' and
                  'Образец голоса' in [cell.cell_contents for cell in f.fn.__closure__ if isinstance(cell.cell_contents,str)])
        iterator = fn(None, [], None)
        next(iterator)
        with patch.object(ui,'record') as journal:
            error = next(iterator)
            self.assertIn('Не получилось', error[-2])
            self.assertIn('Сначала загрузите видео', error[-2])
            self.assertIn('Что дальше', error[-2])
            self.assertTrue(journal.called)
            with self.assertRaises(StopIteration):
                next(iterator)


if __name__=='__main__':
    unittest.main()
