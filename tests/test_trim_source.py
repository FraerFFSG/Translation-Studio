"""Check actual trim contents, repeated edits and the source passed to analysis."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from plugins.scene_studio import plugin as ui
from plugins.scene_studio.studio import pipeline as p
from shared.gradio.gradio_frontend_patch import _asset


class TrimSourceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='scene-trim-regression-')
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        override = patch.object(p,'PROJECTS_DIR',self.folder/'projects')
        override.start()
        self.addCleanup(override.stop)
        self.source = self.folder/'original.mp4'
        p.ff._run([p.ff.FFMPEG,'-y','-v','error',
                   '-f','lavfi','-i','color=red:s=160x96:r=25:d=4',
                   '-f','lavfi','-i','color=green:s=160x96:r=25:d=4',
                   '-f','lavfi','-i','color=blue:s=160x96:r=25:d=4',
                   '-filter_complex','[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]',
                   '-map','[v]','-c:v','libx264','-g','300','-keyint_min','300','-sc_threshold','0',str(self.source)])

    def pixel(self,path,at):
        result = subprocess.run([p.ff.FFMPEG,'-v','error','-ss',str(at),'-i',str(path),
                                 '-frames:v','1','-vf','scale=1:1','-pix_fmt','rgb24','-f','rawvideo','pipe:1'],
                                capture_output=True,check=True,creationflags=p.ff.NO_WINDOW)
        return list(result.stdout[:3])

    def test_two_trims_then_scene_analysis_use_only_current_clip(self):
        first = p.trim_source(self.source,5,10)
        second = p.trim_source(first,1,4)
        self.assertAlmostEqual(p.ff.probe(first)['duration'],5,delta=.15)
        self.assertAlmostEqual(p.ff.probe(second)['duration'],3,delta=.15)
        self.assertEqual(self.pixel(second,0).index(max(self.pixel(second,0))),1) # green at t=6
        self.assertEqual(self.pixel(second,2.6).index(max(self.pixel(second,2.6))),2) # blue at t=8.6
        m = p.Manifest(p.project_dir_for(second))
        p.stage_normalize(m,second,lambda _:None)
        p.stage_scenes(m,.2,lambda _:None)
        self.assertLessEqual(max(s['end'] for s in m.data['scenes']),3.15)
        self.assertEqual(m.data['source'],second)
        self.assertAlmostEqual(m.data['probe']['duration'],3,delta=.15)

    def test_changing_source_clears_previous_scene_table(self):
        old = p.Manifest(p.project_dir_for(self.source))
        old.data['scenes'] = [dict(id=1,start=0,end=12,length=12)]
        old.save()
        self.assertEqual(len(ui.SceneStudioPlugin.source_details(str(self.source))[3]),1)
        clip = p.trim_source(self.source,5,7)
        details = ui.SceneStudioPlugin.source_details(clip)
        self.assertEqual(details[3],[])
        self.assertEqual(details[4]['choices'],[])
        self.assertAlmostEqual(details[2],2,delta=.15)

    def test_analysis_callbacks_read_visible_video_not_stale_state(self):
        app = ui.SceneStudioPlugin()
        with ui.gr.Blocks() as blocks:
            app.state = ui.gr.State({})
            app.create_ui()
        count = 0
        for callback in blocks.fns.values():
            fn = callback.fn
            if getattr(fn,'__name__','')!='wrapped' or 'fn' not in fn.__code__.co_freevars:
                continue
            method = fn.__closure__[fn.__code__.co_freevars.index('fn')].cell_contents
            if method.__name__ in {'run_prepare','run_analyze','run_dub','run_frames'}:
                self.assertIsInstance(callback.inputs[0],ui.gr.Video)
                count += 1
        self.assertEqual(count,4)

    def test_patched_video_modules_parse(self):
        import gradio
        assets = Path(gradio.__file__).parent/'templates/frontend/assets'
        for name in ('Video-C-llMUaJ.js','VideoPreview-D7o0nqyv.js'):
            module = _asset(str(assets/name))
            result = subprocess.run(['node','--check','--input-type=module'],input=module,
                                    text=True,encoding='utf-8',capture_output=True)
            self.assertEqual(result.returncode,0,result.stderr)

    def test_final_progress_payload_keeps_completed_scene_table(self):
        rows = [['S01','00:00.00','00:02.00',2,'нет речи','—','—','—','—','—','—']]
        def run_prepare(*args):
            yield rows,ui.gr.update(choices=['S01'],value=['S01']),'Готово.'
        app = ui.SceneStudioPlugin()
        app.run_prepare = run_prepare
        with ui.gr.Blocks() as blocks:
            app.state = ui.gr.State({})
            app.create_ui()
        fn = next(f.fn for f in blocks.fns.values()
                  if getattr(f.fn,'__name__','')=='wrapped' and 'fn' in f.fn.__code__.co_freevars
                  and f.fn.__closure__[f.fn.__code__.co_freevars.index('fn')].cell_contents is run_prepare)
        final = list(fn(None,.35,'medium',{}))[-1]
        self.assertEqual(final[0],rows)
        self.assertIn('✅',final[-1]['value'])


if __name__=='__main__':
    unittest.main()
