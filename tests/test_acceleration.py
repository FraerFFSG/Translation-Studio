import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from plugins.scene_studio.studio import pipeline as p
from plugins.scene_studio.studio.fast_worker import render_cached_scene
from plugins.scene_studio.studio.voice_worker import split_on_speakers,reference_quality
from plugins.scene_studio.studio.face_tracker import FaceTracker
from plugins.scene_studio.studio.acceleration import word_segments


def media(folder,duration=2):
    source=Path(folder)/'source.mp4'
    p.ff._run([p.ff.FFMPEG,'-y','-v','error','-f','lavfi','-i',f'color=blue:s=96x64:r=10:d={duration}',
               '-f','lavfi','-i',f'sine=duration={duration}','-c:v','libx264','-c:a','aac',str(source)])
    return source


class AccelerationTests(unittest.TestCase):
    def tearDown(self):p.CANCEL.clear()

    def test_one_translation_edit_regenerates_only_one_audio_line(self):
        with tempfile.TemporaryDirectory() as folder:
            m=p.Manifest(folder)
            source=media(folder)
            sample=Path(folder)/'sample.wav'
            p.ff.cut_audio(source,0,1,sample)
            m.data.update(source=str(source),video=str(source),probe=p.ff.probe(source),scenes=[dict(id=1,start=0,end=2,length=2,
                voice_sample=str(sample),segments=[dict(start=0,end=1,text='Hello'),dict(start=1,end=2,text='Bye')],ru=['Привет','Пока'],ru_done=True)])
            calls=[]
            def submit(settings,callbacks):
                calls.append(settings['prompt'])
                return SimpleNamespace(result=lambda:SimpleNamespace(success=True,generated_files=[str(sample)],errors=[]))
            session=SimpleNamespace(submit_task=submit)
            p.stage_voice(m,session,[1],lambda _:None)
            self.assertEqual(len(calls),2)
            rows=p.translation_rows(m);rows[0][-1]='Здравствуйте'
            p.save_translation(m,rows,p.translation_revision(m))
            p.stage_voice(m,session,[1],lambda _:None)
            self.assertEqual(calls,['Привет','Пока','Здравствуйте'])
            self.assertEqual(m.data['scenes'][0]['voice_cache_stats'],dict(generated=1,reused=1))
            scene=m.data['scenes'][0]
            scene.update(dubbed_clip=str(source),fast_lipsync={'signature':'keep'})
            m.data['assembled']=str(source)
            stamp=Path(scene['dub_audio']).stat().st_mtime_ns
            p.stage_voice(m,session,[1],lambda _:None)
            self.assertEqual(len(calls),3)
            self.assertEqual(scene['fast_lipsync']['signature'],'keep')
            self.assertEqual(m.data['assembled'],str(source))
            self.assertEqual(Path(scene['dub_audio']).stat().st_mtime_ns,stamp)
            scene['segments'][0]['tts_revision']=1
            p.invalidate_dub(m,scene)
            p.stage_voice(m,session,[1],lambda _:None)
            self.assertEqual(len(calls),4)
            self.assertEqual(scene['voice_cache_stats']['generated'],1)

    def test_only_changed_lipsync_window_is_rendered_again(self):
        import numpy as np
        import soundfile as sf
        with tempfile.TemporaryDirectory() as folder:
            m=p.Manifest(folder)
            source=media(folder,12)
            audio=Path(folder)/'dub.wav'
            samples=np.sin(np.arange(12*24000)*.03).astype('float32')*.1
            sf.write(audio,samples,24000,subtype='PCM_16')
            scene=dict(id=1,start=0,end=12,dub_audio=str(audio))
            m.data.update(source=str(source),scenes=[scene])
            calls=[]
            class Engine:
                def scene(self,m,window,face):
                    calls.append(window['start'])
                    out=m.folder/'lipsync_fast';out.mkdir(exist_ok=True)
                    path=out/window['_target_name']
                    p.ff.cut_clip(source,window['start'],window['end'],path,96,64)
                    return str(path),dict(frames=round((window['end']-window['start'])*10),rendered_faces=1)
            render_cached_scene(Engine(),m,scene,'main')
            self.assertEqual(calls,[0,5,10])
            samples,_=sf.read(audio,dtype='float32');samples[6*24000:7*24000]=0
            sf.write(audio,samples,24000,subtype='PCM_16')
            target,stats=render_cached_scene(Engine(),m,scene,'main')
            self.assertEqual(calls,[0,5,10,5])
            self.assertEqual(stats['reused_windows'],2)
            self.assertEqual(stats['rendered_windows'],1)
            self.assertAlmostEqual(p.ff.probe(target)['duration'],12,delta=.12)

    def test_tracker_uses_keyframes_and_follows_motion(self):
        import numpy as np
        import cv2
        texture=np.random.default_rng(1).integers(40,240,(70,70,3),dtype='uint8')
        detected=[]
        position=[0]
        def detect(frame,previous,mode):
            detected.append(position[0])
            return (20+position[0],20,90+position[0],90)
        tracker=FaceTracker(detect,interval=5)
        for i in range(20):
            position[0]=i
            frame=np.zeros((120,140,3),dtype='uint8');frame[20:90,20+i:90+i]=texture
            box=tracker.locate(frame,i)
        self.assertLessEqual(len(detected),6)
        self.assertGreaterEqual(tracker.tracked,14)
        self.assertAlmostEqual(box[0],39,delta=3)

    def test_split_at_speaker_change_and_warn_short_reference(self):
        import numpy as np
        segment=dict(start=0,end=2,text='Hello there Good morning',words=[
            dict(start=0,end=.4,word=' Hello'),dict(start=.4,end=.8,word=' there'),
            dict(start=1.1,end=1.5,word=' Good'),dict(start=1.5,end=1.9,word=' morning')])
        split=split_on_speakers(segment,[(0,1,'A'),(1,2,'B')])
        self.assertEqual(len(split),2)
        self.assertEqual(' '.join(s['text'] for s in split),segment['text'])
        self.assertEqual(split[0]['end'],split[1]['start'])
        self.assertEqual(reference_quality(np.ones(24000,dtype='float32')*.1,24000)['quality'],'короткий образец')

    def test_batched_vad_words_are_split_at_real_pauses(self):
        words=[dict(start=0,end=.4,word='Hello',probability=.9),dict(start=.4,end=1.2,word=' there.',probability=.9),
               dict(start=4,end=4.5,word='Good',probability=.2),dict(start=4.5,end=5,word=' morning.',probability=.9)]
        result=word_segments(SimpleNamespace(avg_logprob=-.1),words,'medium')
        self.assertEqual([(s['start'],s['end']) for s in result],[(0,1.2),(4,5)])
        self.assertFalse(result[0]['needs_review'])
        self.assertTrue(result[1]['needs_review'])

    def test_speech_prefill_silence_does_not_squeeze_the_words(self):
        import numpy as np
        import soundfile as sf
        with tempfile.TemporaryDirectory() as folder:
            rate=24000
            speech=np.sin(np.arange(rate//2)*2*np.pi*440/rate)*.1
            source=Path(folder)/'raw.wav';target=Path(folder)/'fitted.wav'
            sf.write(source,np.concatenate([np.zeros(rate*2),speech,np.zeros(rate)]),rate,subtype='PCM_16')
            p.ff.fit_speech(source,.8,target)
            fitted,sr=sf.read(target)
            self.assertAlmostEqual(len(fitted)/sr,.8,delta=.02)
            self.assertGreater(np.mean(abs(fitted)>.02),.45)
            self.assertGreater(abs(fitted[:sr//4]).mean(),.02)

    def test_cfr_decoder_preserves_timestamp_of_variable_rate_clip(self):
        with tempfile.TemporaryDirectory() as folder:
            source=Path(folder)/'vfr.mp4'
            p.ff._run([p.ff.FFMPEG,'-y','-v','error','-f','lavfi','-i','color=red:s=96x64:r=10:d=1',
                       '-f','lavfi','-i','color=blue:s=96x64:r=10:d=1',
                       '-filter_complex',r'[0:v][1:v]concat=n=2:v=1:a=0,setpts=if(lt(N\,10)\,N/(10*TB)\,(1+(N-10)/5)/TB)[v]',
                       '-map','[v]','-fps_mode','vfr','-c:v','libx264',str(source)])
            reader=p.ff.VideoReader(source,0,2.8,10,96,64)
            frames=[]
            try:
                while True:
                    ok,frame=reader.read()
                    if not ok:break
                    frames.append(frame)
            finally:reader.release()
            self.assertGreaterEqual(len(frames),27)
            self.assertGreater(frames[5][0,0,2],200) # red at 0.5s
            self.assertGreater(frames[15][0,0,0],200) # blue at 1.5s


if __name__=='__main__':unittest.main()
