"""Unusual, unfinished and broken files: converted to a normal MP4 or refused with a reason."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from plugins.scene_studio import plugin as ui
from plugins.scene_studio.studio import media_import as mi,pipeline as p

ff=p.ff


class ImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory(prefix='studio-import-')
        cls.folder=Path(cls.temp.name)
        cls.base=cls.folder/'base.mp4'
        cls.make(cls.base,'-c:v','libx264','-pix_fmt','yuv420p','-c:a','aac',source=['-f','lavfi','-i','testsrc2=s=320x240:r=25:d=12','-f','lavfi','-i','sine=d=12'])

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    @classmethod
    def make(cls,target,*codec,source=None):
        ff._run([ff.FFMPEG,'-y','-v','error',*(source or ['-i',str(cls.base)]),*codec,str(target)])
        return target

    def setUp(self):
        override=patch.object(p,'PROJECTS_DIR',self.folder/'projects')
        override.start();self.addCleanup(override.stop)

    def accept(self,path):
        return list(ui.SceneStudioPlugin().accept_video(str(path)))

    def converted(self,path):
        steps=self.accept(path)
        self.assertTrue(p.import_needed(path))
        result=Path(steps[-1][0]);self.assertTrue(result.is_file(),steps[-1])
        self.assertFalse(mi.plan(result).mode);self.assertFalse(p.import_needed(result))
        self.assertFalse(list(result.parent.glob('.partial*')))
        self.assertAlmostEqual(ff.probe(result)['duration'],12,delta=.4)
        return result,steps[-1][1]

    def test_ordinary_video_is_left_alone(self):
        self.assertEqual(mi.plan(self.base).mode,'')
        self.assertEqual(self.accept(self.base)[-1][1],'')
        self.assertFalse(p.import_needed(self.base))

    def test_other_container_keeps_the_picture(self):
        path=self.make(self.folder/'cam.ts','-c','copy')
        self.assertEqual(mi.plan(path).mode,'copy')
        result,note=self.converted(path)
        self.assertIn('без изменений',note);self.assertEqual(result.name,'cam.mp4')
        with patch.object(mi.subprocess,'Popen',side_effect=AssertionError('converted twice')):self.accept(path)

    def test_old_codec_is_encoded(self):
        self.converted(self.make(self.folder/'old.avi','-c:v','mpeg4','-c:a','mp3'))

    def test_original_voices_are_chosen(self):
        path=self.make(self.folder/'film.mkv','-map','0:v','-map','0:a','-map','0:a','-c','copy','-metadata:s:a:0','language=rus','-metadata:s:a:1','language=ger')
        chosen=mi.plan(path)
        self.assertEqual((chosen.mode,chosen.audio),('copy',2));self.assertIn('2-я, немецкая',chosen.sound)
        result,note=self.converted(path);self.assertIn('Звуковых дорожек: 2',note)
        self.assertEqual(sum(s['codec_type']=='audio' for s in ff.stream_info(result)),1)

    def test_dvd_picture_gets_its_real_shape(self):
        path=self.make(self.folder/'dvd.mpg','-vf','scale=720:576,setsar=64/45','-c:v','mpeg2video','-b:v','3M','-c:a','mp2')
        info=ff.probe(self.converted(path)[0]);self.assertEqual((info['width'],info['height']),(1024,576))

    def test_phone_clip_has_upright_size(self):
        path=self.folder/'phone.mp4'
        ff._run([ff.FFMPEG,'-y','-v','error','-display_rotation','90','-i',str(self.base),'-c','copy',str(path)])
        info=ff.probe(path);self.assertEqual((info['width'],info['height']),(240,320))

    def test_cover_picture_is_not_the_film(self):
        cover=self.make(self.folder/'cover.png','-frames:v','1')
        path=self.folder/'cover.mp4'
        ff._run([ff.FFMPEG,'-y','-v','error','-i',str(cover),'-i',str(self.base),'-map','0:v','-map','1','-c','copy','-disposition:v:0','attached_pic',str(path)])
        self.assertEqual(ff.probe(path)['duration'],ff.probe(self.base)['duration'])
        self.assertEqual(ff.probe(path)['width'],320)

    def test_bad_files_are_explained(self):
        half=self.folder/'half.mp4';half.write_bytes(self.base.read_bytes()[:20000])
        text=self.folder/'text.mp4';text.write_text('no video here',encoding='utf-8')
        empty=self.folder/'empty.mp4';empty.touch()
        sound=self.make(self.folder/'sound.m4a','-vn','-c:a','copy')
        for path,words in ((half,'не до конца'),(text,'не похож'),(empty,'0 байт'),(sound,'только звук')):
            value,note=self.accept(path)[-1]
            self.assertIsNone(value);self.assertIn(words,note)
            self.assertTrue(p.import_needed(path))
        self.assertFalse(list((self.folder/'projects').glob('half*')))

    def test_project_begun_with_a_raw_file_goes_on(self):
        path=self.make(self.folder/'begun.avi','-c:v','mpeg4','-c:a','mp3')
        p.Manifest(p.project_dir_for(path)).save()
        self.assertFalse(p.import_needed(path));self.assertEqual(self.accept(path)[-1][1],'')

    def test_closed_page_stops_the_conversion(self):
        path=self.make(self.folder/'closed.avi','-c:v','mpeg4','-c:a','mp3')
        steps=ui.SceneStudioPlugin().accept_video(str(path));next(steps)
        work=mi.convert(path,self.folder/'x'/'closed.mp4',mi.plan(path))
        next(work);work.close()
        self.assertFalse(list((self.folder/'x').iterdir()))


if __name__=='__main__':unittest.main()
