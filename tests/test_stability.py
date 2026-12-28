"""Regression checks for cancellation and misleading completion/progress."""
import sys
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from plugins.scene_studio import plugin as ui
from plugins.scene_studio.studio import pipeline as p


class StabilityTests(unittest.TestCase):
    def tearDown(self):
        p.CANCEL.clear()

    def test_error_does_not_yield_success(self):
        app = ui.SceneStudioPlugin()
        def work(log):
            raise RuntimeError('inference failed')
        with self.assertRaisesRegex(ui.gr.Error, 'inference failed'):
            list(app._run_threaded(work))
        self.assertFalse(p.WORK_LOCK.locked())

    def test_cancel_stops_actual_child_process(self):
        original = subprocess.Popen
        children = []
        def launch(*args, **kwargs):
            process = original([sys.executable, '-c', 'import time; time.sleep(60)'], **kwargs)
            children.append(process)
            return process
        p.WORK_LOCK.acquire()
        timer = threading.Timer(0.5, p.cancel_current)
        timer.start()
        started = time.monotonic()
        try:
            with tempfile.TemporaryDirectory() as folder, patch.object(p.subprocess, 'Popen', side_effect=launch):
                with self.assertRaises(p.TaskCancelled):
                    p.run_people_worker(folder, lambda msg: None)
            self.assertIsNotNone(children[0].poll())
            self.assertLess(time.monotonic() - started, 8)
        finally:
            timer.cancel()
            p.WORK_LOCK.release()

    def test_resume_skips_completed_scenes(self):
        with tempfile.TemporaryDirectory() as folder:
            m = p.Manifest(folder)
            m.data['scenes'] = [{'id': 1, 'people_done': True}]
            class NoModel:
                def describe_people(self, image):
                    raise AssertionError('completed scene must not run inference')
            p.stage_people(m, NoModel(), lambda msg: None)
            self.assertTrue(m.done('people'))

    def test_stop_bypasses_gradio_queue(self):
        app = ui.SceneStudioPlugin()
        with ui.gr.Blocks() as blocks:
            app.state = ui.gr.State({})
            app.create_ui()
        stop = [f for f in blocks.fns.values() if getattr(f.fn, '__name__', '') == 'run_cancel']
        self.assertEqual(len(stop), 1)
        self.assertFalse(stop[0].queue)


if __name__ == '__main__':
    unittest.main()
