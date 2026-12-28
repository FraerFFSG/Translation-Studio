"""The film sounds like the original with other words, and every player can keep picture and sound together."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import numpy as np
import soundfile as sf
from plugins.scene_studio.studio import background_worker as bw,pipeline as p,soundtrack as st

ff,RATE=p.ff,st.RATE


def tone(hertz,seconds,level):
    return (np.sin(2*np.pi*hertz*np.arange(round(seconds*RATE))/RATE)*level).astype('float32')


def strength(audio,hertz):
    """Level of one tone in a piece of sound."""
    audio=audio.mean(axis=1) if audio.ndim>1 else audio
    spectrum=np.abs(np.fft.rfft(audio*np.hanning(len(audio))))*4/len(audio)
    at=round(hertz*len(audio)/RATE)
    return float(spectrum[max(0,at-4):at+5].max())


class SoundTests(unittest.TestCase):
    """music 300 Hz, original voices 1000 Hz, Russian lines 2000 Hz"""
    def setUp(self):
        temp=tempfile.TemporaryDirectory(prefix='studio-sound-');self.addCleanup(temp.cleanup)
        self.folder=Path(temp.name);seconds=12
        self.voice=np.zeros(seconds*RATE,'float32');self.music=tone(300,seconds,.05)
        for start,end,level in ((1,2.5,.02),(4,5.5,.3),(7,8,.1),(9.5,10.5,.1)):  # whisper, shout, usual, laughter nobody transcribed
            self.voice[round(start*RATE):round(end*RATE)]=tone(1000,end-start,level)
        sf.write(self.folder/'sound.wav',self.voice+self.music,RATE)
        self.source=self.folder/'source.mp4'
        ff._run([ff.FFMPEG,'-y','-v','error','-f','lavfi','-i',f'testsrc2=s=320x240:r=25:d={seconds}','-i',str(self.folder/'sound.wav'),'-c:v','libx264','-pix_fmt','yuv420p','-c:a','aac','-b:a','256k',str(self.source)])
        self.m=p.Manifest(self.folder/'project');self.m.folder.mkdir(exist_ok=True)
        lines,entries=[(1,2.5),(4,5.5),(7,8)],{}
        for i,((a,b),level) in enumerate(zip(lines,(.5,.01,.1))):
            path=self.folder/f'line{i}.wav';sf.write(path,tone(2000,b-a,level),RATE)
            entries[f'{a:.3f}:{b:.3f}']=dict(fitted=str(path))
        self.m.data.update(source=str(self.source),video=str(self.source),probe=ff.probe(self.source),scenes=[dict(id=1,start=0,end=float(seconds),length=seconds,dub_audio='x',
            ru=['а','б','в'],speech_lines=entries,segments=[dict(start=float(a),end=float(b),text='x') for a,b in lines])])

    def separate(self):
        out=self.m.folder/'background';out.mkdir(exist_ok=True)
        for name,audio in (('mix',self.voice+self.music),('vocals',self.voice)):sf.write(out/f'{name}.flac',np.stack([audio*bw.LEVEL]*2,1),RATE,subtype='PCM_16')
        self.m.data['background']=dict(source=st.source_stamp(self.m),regions=[[0,12]],speech=[[1,2.5],[4,5.5],[7,8]])

    def build(self):
        target=self.folder/'out.wav';ok=st.build(self.m,target,lambda _:None)
        return ok,sf.read(target,dtype='float32')[0]

    def piece(self,audio,start,end):return audio[round(start*RATE):round(end*RATE)]

    def test_a_breath_before_the_line_does_not_delay_it(self):
        path=self.folder/'take.wav';word=tone(2000,1,.3)
        sf.write(path,np.concatenate([tone(500,1.3,.002),word]),RATE)
        self.assertLess(abs(len(st.promptly(sf.read(path,dtype='float32')[0]))/RATE-1.06),.03)
        self.assertEqual(len(st.promptly(word)),len(word))
        ff.fit_speech(path,2,self.folder/'fit.wav');self.assertLess(ff.speech_length(self.folder/'fit.wav'),1.2)

    def test_a_nearly_silent_take_is_recorded_again(self):
        path=self.folder/'raw.wav';sf.write(path,np.concatenate([tone(500,.1,.002),np.zeros(RATE,'float32')]),RATE)
        self.assertEqual(ff.speech_length(path),0)
        self.assertGreater(p.best_take(path)[1],0)  # still usable when nothing better came

    def test_a_long_film_still_fits_a_usual_usb_stick(self):
        for hours in (.1,1,2,3):
            args=ff.film_encoder(25,hours*3600);ceiling=int(args[args.index('-maxrate')+1][:-1])
            self.assertLessEqual((ceiling+192)*1000/8*hours*3600,4.0e9);self.assertLessEqual(ceiling,20000)

    def test_only_the_translated_lines_change(self):
        self.separate();ok,film=self.build();self.assertTrue(ok);self.assertEqual(len(film),12*RATE)
        for start,end in ((1.2,2.3),(4.2,5.3),(7.2,7.8)):
            part=self.piece(film,start,end)
            self.assertLess(strength(part,1000),.002);self.assertAlmostEqual(strength(part,300),.05,delta=.004);self.assertGreater(strength(part,2000),.02)
        laughter=self.piece(film,9.7,10.3)
        self.assertAlmostEqual(strength(laughter,1000),.1,delta=.005)
        np.testing.assert_allclose(self.piece(film,8.4,9.4)[:,0],self.piece(self.music,8.4,9.4),atol=.002)

    def test_quiet_and_loud_lines_come_together(self):
        self.separate();_,film=self.build()
        levels=[20*np.log10(strength(self.piece(film,a,b),2000)) for a,b in ((1.2,2.3),(4.2,5.3),(7.2,7.8))]
        self.assertLess(max(levels)-min(levels),7)  # the takes differed by 34 dB, the original lines by 23
        self.assertGreater(levels[1],levels[0])     # a shout is still louder than a whisper

    def test_what_stays_of_the_original_voice_can_be_chosen(self):
        self.separate();self.m.data['scenes'][0]['ru'][2]=''
        words,laughter=lambda film:strength(self.piece(film,7.2,7.8),1000),lambda film:strength(self.piece(film,9.7,10.3),1000)
        film=self.build()[1];self.assertLess(words(film),.002);self.assertAlmostEqual(laughter(film),.1,delta=.005)
        self.m.data['background']['speech'].append([9.6,10.2]);film=self.build()[1];self.assertLess(laughter(film),.002)  # words nobody recognised
        self.m.data['original_voice']='all';film=self.build()[1];self.assertGreater(min(words(film),laughter(film)),.09)
        self.m.data['original_voice']='none';self.m.data['background']['speech']=[];film=self.build()[1];self.assertLess(max(words(film),laughter(film)),.002)
        self.assertAlmostEqual(strength(self.piece(film,9.7,10.3),300),.05,delta=.004)

    def starts(self,film):
        """When every Russian line is first heard."""
        step=441;level=np.array([strength(film[i:i+2*step],2000) for i in range(0,len(film)-2*step,step)])>.01
        return [i*.01 for i in np.flatnonzero(level[1:]&~level[:-1])+1]

    def test_russian_line_begins_with_the_original_voice(self):
        self.separate();scene=self.m.data['scenes'][0]
        def move(i,start):  # speech recognition noticed the line at another moment
            g=scene['segments'][i];entry=scene['speech_lines'].pop(f"{g['start']:.3f}:{g['end']:.3f}");g['start']=start
            scene['speech_lines'][f"{start:.3f}:{g['end']:.3f}"]=entry
        move(0,1.6);move(1,3.8);move(2,7.05)
        for found,true in zip(self.starts(self.build()[1]),(1,4,7)):self.assertAlmostEqual(found,true,delta=.06)
        path=scene['speech_lines']['1.600:2.500']['fitted'];sf.write(path,np.concatenate([np.zeros(4410,'float32'),tone(2000,1,.5)]),RATE)
        self.assertAlmostEqual(self.starts(self.build()[1])[0],1,delta=.06)  # silence in the take doesn't count
        target=self.folder/'out.wav';st.build(self.m,target,lambda _:None,[(0,12)])  # lips were made for the old times
        self.assertAlmostEqual(self.starts(sf.read(target,dtype='float32')[0])[1],3.8,delta=.06)

    def test_silent_end_of_a_take_does_not_delay_the_next_line(self):
        self.separate();path=self.m.data['scenes'][0]['speech_lines']['1.000:2.500']['fitted']
        sf.write(path,np.concatenate([tone(2000,1.5,.3),np.zeros(2*RATE,'float32')]),RATE)
        g=self.m.data['scenes'][0]['segments'][1];entry=self.m.data['scenes'][0]['speech_lines'].pop('4.000:5.500');g['start']=4.3;self.m.data['scenes'][0]['speech_lines']['4.300:5.500']=entry
        self.assertAlmostEqual(self.starts(self.build()[1])[1],4,delta=.06)

    def test_soft_first_syllable_belongs_to_the_line(self):
        sound=np.zeros(3*RATE,'float32');sound[RATE:2*RATE]=tone(1000,1,.2);sound[round(.8*RATE):round(.94*RATE)]=tone(1000,.14,.03)
        self.assertAlmostEqual(st.voice_start(np.stack([sound]*2,1),0.,1.1,2.,0.,[[1.,2.]]),.8,delta=.03)
        self.assertAlmostEqual(st.voice_start(np.stack([sound]*2,1),0.,1.1,2.,.95,[[1.,2.]]),1.,delta=.06)  # that was the line before

    def test_line_does_not_begin_inside_the_one_before(self):
        self.separate();scene=self.m.data['scenes'][0]
        sf.write(scene['speech_lines']['4.000:5.500']['fitted'],tone(2000,2.9,.1),RATE)  # sounds until 6.9
        self.m.data['background']['speech'][2]=[6.4,8];self.voice[round(6.4*RATE):7*RATE]=tone(1000,.6,.1);speech=self.m.data['background'];self.separate();self.m.data['background']=speech
        voice=lambda **k:st.voice_start(np.stack([self.voice[6*RATE:8*RATE]]*2,1),6.,7.,8.,5.5,[[6.4,8]])
        self.assertAlmostEqual(voice(),6.4,delta=.05)
        film=self.build()[1];self.assertLess(strength(self.piece(film,6.45,6.85),2000),.2)

    def test_without_separation_the_original_is_turned_down(self):
        ok,film=self.build();self.assertFalse(ok)
        self.assertLess(strength(self.piece(film,4.2,5.3),1000),.05);self.assertAlmostEqual(strength(self.piece(film,8.5,9.3),300),.05,delta=.004)

    def test_separation_is_repeated_only_when_needed(self):
        self.assertFalse(st.background_ready(self.m));self.separate();self.assertTrue(st.background_ready(self.m))
        self.m.data['background']['regions']=[[0,6]];self.assertFalse(st.background_ready(self.m))
        self.m.data['background'].update(regions=[[0,12]]);self.m.data['background'].pop('speech');self.assertFalse(st.background_ready(self.m))
        self.assertEqual(bw.missing([],700),[[0.,300.],[300.,600.],[600.,700]]);self.assertEqual(bw.missing([[0,700]],700),[])
        self.m.data['background']=dict(source=st.source_stamp(self.m),regions=[[0,5],[5,12]],speech=[])  # a line across two pieces must not spoil everything
        self.assertTrue(st.background_ready(self.m));self.assertLess(strength(self.piece(self.build()[1],4.2,5.3),1000),.002)
        self.assertEqual(bw.missing([[1.5,3],[2,5],[9,10]],12),[[0.,1.5],[5,9],[10,12]])  # an older version separated only the lines

    def film(self,parts):
        audio,output=self.folder/'track.wav',self.folder/'film.mp4'
        sf.write(audio,np.stack([self.music]*2,1),RATE);ff.render_film(self.source,parts,audio,output)
        read=lambda kind:[x.split(',') for x in ff._run([ff.FFPROBE,'-v','error','-select_streams',kind,'-show_entries','packet=pts_time,flags','-of','csv=p=0',str(output)]).stdout.split()]
        return output,ff.stream_info(output),read('v:0'),read('a:0')

    def check_everyday_file(self,output,streams,video,audio,frames=300):
        picture,sound=streams
        self.assertEqual((picture['codec_name'],picture['profile'],picture['pix_fmt'],picture['r_frame_rate'],picture['avg_frame_rate']),('h264','High','yuv420p','25/1','25/1'))
        self.assertEqual((sound['codec_name'],sound['profile'],sound['sample_rate'],sound['channels']),('aac','LC','48000',2))
        self.assertLessEqual(picture['level'],42);self.assertEqual(len(video),frames)
        times=sorted(float(x[0]) for x in video);self.assertLess(max(abs(b-a-.04) for a,b in zip(times,times[1:])),.001)
        times=[float(x[0]) for x in audio];self.assertLess(max(abs(b-a-1024/48000) for a,b in zip(times,times[1:])),.0002)
        keys=sorted(float(x[0]) for x in video if 'K' in x[1]);self.assertLessEqual(max(b-a for a,b in zip(keys,keys[1:])),1.001)
        self.assertAlmostEqual(float(picture['duration']),float(sound['duration']),delta=.05)
        head=output.read_bytes()[:4000];self.assertIn(b'moov',head)  # rewinding does not have to look for the index at the end

    def test_film_is_one_continuous_everyday_mp4(self):
        self.check_everyday_file(*self.film([(0.,12.,None)]))

    def test_replaced_scenes_do_not_shift_the_rest(self):
        clip=self.folder/'clip.mp4'  # a little too short, another size and rate
        ff._run([ff.FFMPEG,'-y','-v','error','-f','lavfi','-i','color=red:s=160x120:r=30:d=0.9','-c:v','libx264','-pix_fmt','yuv420p',str(clip)])
        parts,cursor=[],0.
        for i in range(9):
            start=round(.613+i*1.217,3);parts+=[(cursor,start,None),(start,round(start+1.013,3),str(clip))];cursor=round(start+1.013,3)
        output,*rest=self.film([*parts,(cursor,12.,None)]);self.check_everyday_file(output,*rest)
        red=lambda at:np.frombuffer(subprocess.run([ff.FFMPEG,'-v','error','-ss',str(at),'-i',str(output),'-frames:v','1','-vf','crop=40:40:20:100,scale=1:1','-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True,creationflags=ff.NO_WINDOW).stdout,'uint8')
        last=parts[-1];self.assertGreater(int(red(last[0]+.5)[0]),200)

    def test_power_of_pieces(self):
        sound=np.random.default_rng(0).normal(size=1003).astype('float32')
        np.testing.assert_allclose(st.powers(sound,100),[(sound[i:i+100]**2).mean() for i in range(0,1003,100)],rtol=1e-5);self.assertEqual(len(st.powers(sound[:0],100)),0)

    def usual(self,*options,name='usual.mp4',rate='25',size='320x240'):
        path=self.folder/name
        ff._run([ff.FFMPEG,'-y','-v','error','-f','lavfi','-i',f'testsrc2=s={size}:r={rate}:d=12','-f','lavfi','-i','sine=d=12','-c:v','libx264','-pix_fmt','yuv420p','-g','125','-c:a','aac',*options,str(path)])
        return path

    def test_untouched_picture_is_not_encoded_again(self):
        self.source=self.usual();self.assertTrue(ff.plays_everywhere(self.source));self.assertTrue(ff.plays_everywhere(self.source,5))
        with patch.object(ff,'_encode_film') as encode:output,(picture,sound),video,audio=self.film([(0.,12.,None)])
        encode.assert_not_called()
        pictures=lambda path:ff._run([ff.FFMPEG,'-v','error','-i',str(path),'-map','0:v:0','-f','md5','-']).stdout
        self.assertEqual(pictures(output),pictures(self.source));self.assertEqual(len(video),300)
        self.assertEqual((sound['codec_name'],sound['channels']),('aac',2));self.assertAlmostEqual(float(picture['duration']),float(sound['duration']),delta=.05)
        self.assertIn(b'moov',output.read_bytes()[:4000])

    def test_unusual_picture_is_encoded(self):
        for name,options in dict(keys=('-g','300','-keyint_min','300','-sc_threshold','0'),deep=('-pix_fmt','yuv420p10le'),hevc=('-c:v','libx265','-x265-params','log-level=none'),
                                 gaps=('-vf',"select='not(between(n,60,75))'",'-fps_mode','vfr')).items():
            self.assertFalse(ff.plays_everywhere(self.usual(*options,name=name+'.mp4')),name)
        self.assertFalse(ff.plays_everywhere(self.usual(name='big.mp4',size='2560x1440')))

    def test_processor_helps_when_the_card_refuses(self):
        refused=[*ff.film_encoder(25)];refused[refused.index('-preset')+1]='no-such-preset'
        encoder=ff.film_encoder
        with patch.object(ff,'nvenc_available',lambda:True),patch.object(ff,'film_encoder',lambda fps,seconds=0,gpu=True:refused if gpu else encoder(fps,seconds,False)):
            sf.write(self.folder/'t.wav',np.stack([self.music]*2,1),RATE)
            self.assertEqual(ff.render_film(self.source,[(0.,12.,None)],self.folder/'t.wav',self.folder/'film.mp4'),'cpu')
            tiny=self.folder/'tiny.mp4'
            ff._run([ff.FFMPEG,'-y','-v','error','-i',str(self.source),'-t','1','-vf','scale=64:48','-an',*ff.video_encoder(20),str(tiny)])  # NVENC takes nothing this small
        self.assertEqual(ff.probe(tiny)['width'],64)

    def test_stop_is_not_taken_for_a_broken_card(self):
        def stop(_):raise p.TaskCancelled('стоп')
        sf.write(self.folder/'t.wav',np.stack([self.music]*2,1),RATE)
        with patch.object(ff,'nvenc_available',lambda:True),patch.object(ff,'film_encoder',lambda *_:ff.video_encoder(20)),patch.object(ff,'video_encoder',lambda *_:['-c:v','libx264']):
            with self.assertRaises(p.TaskCancelled):ff.render_film(self.source,[(0.,12.,None)],self.folder/'t.wav',self.folder/'film.mp4',stop)

    def test_stop_ends_all_pieces(self):
        def stop(done):
            if done>.2:raise p.TaskCancelled('стоп')
        jobs=[(['-f','lavfi','-i','testsrc2=s=640x360:r=25:d=600','-c:v','libx264','-preset','slow',str(self.folder/f'{i}.mp4')],600) for i in range(9)]
        import time;began=time.monotonic()
        with self.assertRaises(p.TaskCancelled):ff._together(jobs,stop)
        self.assertLess(time.monotonic()-began,15);self.assertLessEqual(len(list(self.folder.glob('?.mp4'))),5)

    def test_frame_rates_and_sizes_are_usual(self):
        rate=lambda nominal,average:ff.film_rate(dict(nominal_fps=nominal,fps=average))[0]
        self.assertEqual([rate(25,24.949),rate(29.97,29.97),rate(23.976,23.976),rate(30,30),rate(90000,24.9),rate(120,120)],['25/1','30000/1001','24000/1001','30/1','25/1','60/1'])
        self.assertEqual([ff.film_size(3840,2160),ff.film_size(1080,1920),ff.film_size(1280,720),ff.film_size(853,480)],[(1920,1080),(1080,1920),(1280,720),(852,480)])

    def test_film_joins_untouched_scenes(self):
        clip=self.folder/'lip.mp4';clip.touch()
        self.m.data['scenes']=[dict(id=i,start=float(i),end=float(i+1),segments=[]) for i in range(12)];self.assertEqual(p.film_parts(self.m),[(0.,12.,None)])
        self.m.data['scenes'][3]['dubbed_clip']=str(clip)
        self.assertEqual(p.film_parts(self.m),[(0.,3.,None),(3.,4.,str(clip)),(4.,12.,None)]);self.assertEqual(p.film_parts(self.m,False),[(0.,12.,None)])


if __name__=='__main__':unittest.main()
