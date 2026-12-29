"""A clone from GitHub lands in a folder with another name and without MuseTalk's code."""
import io
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import requests
from ..studio import fast_assets,worker_runner

PLUGIN=Path(__file__).resolve().parents[1]
WORKERS=('asr_worker','background_worker','fast_worker','people_worker','review_worker','speech_worker','translation_worker','voice_worker')


class InstallTests(unittest.TestCase):
    def test_workers_start_from_a_folder_with_another_name(self):
        """The name of the repository has a hyphen, which no import statement accepts."""
        with tempfile.TemporaryDirectory() as root:
            clone=Path(root).resolve()/'plugins'/'Translation-Studio'
            shutil.copytree(PLUGIN,clone,ignore=shutil.ignore_patterns('vendor','.git','__pycache__','user_settings.json'))
            (Path(root)/'shared').mkdir()
            probe=clone/'studio'/'probe_worker.py'
            probe.write_text('import importlib,sys\n'
                             f'for name in {WORKERS!r}:importlib.import_module("."+name,__package__)\n'
                             'from .worker_runner import log\n'
                             'from .fast_assets import VENDOR\n'
                             'log("|".join([__package__,*sys.argv[1:],str(VENDOR)]))\n',encoding='utf-8')
            said=[]
            with patch.object(worker_runner,'__file__',str(clone/'studio'/'worker_runner.py')):
                worker_runner.run('probe_worker.py',root,said.append,extra=['--scenes','1,2'])
            self.assertEqual(said,['|'.join(['plugins.Translation-Studio.studio',root,'--scenes','1,2',str(clone/'vendor'/'MuseTalk')])])

    def test_no_file_names_its_own_folder(self):
        for path in [PLUGIN/'plugin.py',*(PLUGIN/'studio').glob('*.py')]:
            self.assertNotIn('plugins.scene_studio',path.read_text(encoding='utf-8'),path.name)

    def archive(self,*names):
        box=io.BytesIO()
        with zipfile.ZipFile(box,'w') as target:
            for name in names:target.writestr('MuseTalk-6996/'+name,name)
        return SimpleNamespace(content=box.getvalue(),raise_for_status=lambda:None)

    def test_musetalk_code_is_fetched_once(self):
        with tempfile.TemporaryDirectory() as root:
            vendor=Path(root)/'vendor'/'MuseTalk'
            answer=self.archive('musetalk/models/unet.py','LICENSE','assets/demo.mp4')
            with patch.object(fast_assets,'VENDOR',vendor),patch.object(requests,'get',return_value=answer) as get:
                fast_assets.ensure_vendor(lambda _:None)
                fast_assets.ensure_vendor(lambda _:None)
            self.assertEqual(get.call_count,1)
            self.assertIn(fast_assets.VENDOR_COMMIT,get.call_args[0][0])
            self.assertEqual(sorted(p.relative_to(vendor).as_posix() for p in vendor.rglob('*') if p.is_file()),['LICENSE','musetalk/models/unet.py'])

    def test_no_internet_is_explained(self):
        with tempfile.TemporaryDirectory() as root:
            vendor=Path(root)/'vendor'/'MuseTalk'
            with patch.object(fast_assets,'VENDOR',vendor),patch.object(requests,'get',side_effect=requests.ConnectionError('x')):
                with self.assertRaisesRegex(RuntimeError,'интернет'):fast_assets.ensure_vendor(lambda _:None)
            self.assertFalse(vendor.exists())

    def test_foreign_paths_are_refused(self):
        with tempfile.TemporaryDirectory() as root:
            vendor=Path(root)/'vendor'/'MuseTalk'
            with patch.object(fast_assets,'VENDOR',vendor),patch.object(requests,'get',return_value=self.archive('musetalk/../../../evil.py')):
                with self.assertRaisesRegex(RuntimeError,'повреждён'):fast_assets.ensure_vendor(lambda _:None)
            self.assertFalse((Path(root)/'evil.py').exists())


if __name__=='__main__':unittest.main()
