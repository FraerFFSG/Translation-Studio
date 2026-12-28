"""What can be checked of the synthesizer without a video card: choosing samples, checking and repeating lines."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import soundfile as sf
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from plugins.scene_studio.studio import speech_worker as sw


class Speaker:
    """Says every text as a tone; the listener reads the words back from its own notes."""
    rate=24000
    def __init__(self,length=lambda text,seconds,seed:seconds or 1.):self.length,self.calls,self.notes=length,[],{}
    def voice(self,path,text):return str(path),text
    def say(self,texts,voices,seconds,seed):
        self.calls.append((list(texts),list(seconds),seed));result=[]
        for text,s in zip(texts,seconds):
            sound=np.sin(np.arange(round(self.length(text,s,seed)*self.rate))*.1).astype('float32')*.3*(1-1e-4*len(self.notes))
            self.notes[sound.tobytes()[:400]]=(text,s,seed);result.append(sound)
        return result


class Listener:
    def __init__(self,speaker,heard=lambda text,seconds,seed:text):self.speaker,self.heard=speaker,heard
    def hear(self,sound,rate,language=None):
        key=np.asarray(sound,'float32').tobytes()[:400]
        note=self.speaker.notes.get(key)
        return (self.heard(*note),'ru') if note else ('We are here','en')


class SpeechTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.folder=Path(self.tmp.name)
        write=patch.object(sf,'write',lambda path,sound,rate,**_:self.write(path,sound,rate));write.start();self.addCleanup(write.stop)

    original=staticmethod(sf.write)
    def write(self,path,sound,rate):self.original(path,sound,rate,subtype='FLOAT')

    def job(self,text,target=2.):
        name=str(self.folder/str(abs(hash(text))))
        return dict(text=text,voice='A',target=target,raw=name+'.wav',short=name+'_fast.wav')

    def test_share_of_wrong_letters(self):
        self.assertEqual(sw.mistakes('Привет, ёжик!','привет ежик'),0)
        self.assertGreater(sw.mistakes('После этого перехода','Listen like kidding'),.8)

    def test_sample_ends_with_a_whole_phrase(self):
        rate=1000;audio=np.ones(12*rate,'float32')
        self.assertAlmostEqual(len(sw.whole_phrases(audio,rate,[[50,54],[60,65],[70,73]]))/rate,9.3,delta=.01)
        audio[8200:8300]=0  # one long recording of the user
        self.assertAlmostEqual(len(sw.whole_phrases(audio,rate,None))/rate,8.35,delta=.1)

    def test_foreign_voice_gets_a_russian_sample_once(self):
        speaker=Speaker();sample=self.folder/'voice.wav';sf.write(sample,np.ones(9*24000,'float32')*.1,24000)
        good=sw.PHRASES[2];listener=Listener(speaker,lambda text,seconds,seed:text if text==good else 'каша')
        voice=dict(sample=str(sample),digest='abc',name='Анна',intervals=None)
        with patch.object(sw,'likeness',lambda a,r,takes,s:[.6]*len(takes)):
            path,text=sw.russian_sample(voice,self.folder/'voices',speaker,listener)
            self.assertEqual(text,good);self.assertEqual(sw.russian_sample(voice,self.folder/'voices',speaker,listener),(path,text))
        self.assertEqual(len(speaker.calls),1)

    def test_unclear_line_is_recorded_again_and_a_long_one_shorter(self):
        speaker=Speaker(lambda text,seconds,seed:seconds or (4. if text=='Длинная' else 1.))
        listener=Listener(speaker,lambda text,seconds,seed:'шум' if text=='Трудная' and seed==7 else text)
        jobs=[self.job('Трудная'),self.job('Длинная'),self.job('Простая')]
        sw.record(jobs,{'A':None},speaker,listener,1.3)
        self.assertEqual([c[0] for c in speaker.calls],[['Трудная','Длинная','Простая'],['Трудная'],['Длинная']])
        self.assertAlmostEqual(speaker.calls[-1][1][0],2.5,delta=.05)  # not faster than 1.6 times
        self.assertTrue(all(Path(j['raw']).is_file() for j in jobs))
        self.assertEqual([Path(j['short']).is_file() for j in jobs],[False,True,False])
        calls=len(speaker.calls);sw.record(jobs,{'A':None},speaker,listener,1.3);self.assertEqual(len(speaker.calls),calls)

    def test_hurried_take_that_nobody_understands_is_not_used(self):
        speaker=Speaker(lambda text,seconds,seed:seconds or 4.);listener=Listener(speaker,lambda text,seconds,seed:'бу' if seconds else text)
        job=self.job('Очень длинная реплика');sw.record([job],{'A':None},speaker,listener,1.3)
        self.assertTrue(Path(job['raw']).is_file());self.assertFalse(Path(job['short']).is_file())


if __name__=='__main__':unittest.main()
