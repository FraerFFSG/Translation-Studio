"""Voice-reference priority, overlap editing and no silent stock-voice fallback."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import numpy as np
import soundfile as sf
from plugins.scene_studio.studio import pipeline as p
from plugins.scene_studio.studio.voice_worker import exclusive_turns,annotate,rebuild_samples
from plugins.scene_studio.studio import editor,speakers
from plugins.scene_studio import plugin as ui


class VoiceTests(unittest.TestCase):
    def test_overlaps_and_clean_reference_intervals(self):
        turns=[(0,3,'A'),(1,2,'B'),(4,6,'A')]
        self.assertEqual(exclusive_turns(turns,'A'),[(0,1),(2,3),(4,6)])
        segment=dict(start=.5,end=2.5)
        voices={'A':dict(sample='a.wav'),'B':dict(sample='b.wav')}
        annotate(segment,turns,voices)
        self.assertEqual(segment['speaker'],'A')
        self.assertEqual(segment['overlapping_speakers'],['A','B'])
        self.assertTrue(segment['voice_assignment_warning'])

    def test_reanalysis_clears_old_speaker_and_overlap(self):
        segment=dict(start=0,end=1,speaker='OLD',original_voice_sample='old.wav',overlapping_speakers=['OLD','OTHER'])
        annotate(segment,[(2,3,'NEW')],{'NEW':dict(sample='new.wav')})
        self.assertNotIn('speaker',segment)
        self.assertNotIn('original_voice_sample',segment)
        self.assertNotIn('overlapping_speakers',segment)
        self.assertIn('не определён',segment['voice_assignment_warning'])

    def test_explicit_line_override_then_manual_then_original(self):
        with tempfile.TemporaryDirectory() as folder:
            m=p.Manifest(folder)
            paths=[]
            for name in ('original','manual','other'):
                path=Path(folder)/(name+'.wav')
                path.touch()
                paths.append(str(path))
            scene={'id':1,'voice_sample':paths[1],'segments':[]}
            segment={'original_voice_sample':paths[0]}
            m.data['scenes']=[scene]
            m.data['voices']={'OTHER':dict(name='Другой персонаж',sample=paths[2])}
            self.assertEqual(p.voice_for_line(m,scene,segment),paths[1])
            segment['voice_override']='OTHER'
            self.assertEqual(p.voice_for_line(m,scene,segment),paths[2])
            segment.pop('voice_override');scene.pop('voice_sample')
            self.assertEqual(p.voice_for_line(m,scene,segment),paths[0])

    def test_missing_original_does_not_use_stock_voice(self):
        with tempfile.TemporaryDirectory() as folder:
            m=p.Manifest(folder)
            m.data['scenes']=[dict(id=1,start=0,end=2,ru=['Привет'],segments=[dict(start=0,end=2,text='Hello')])]
            session=SimpleNamespace(submit_task=Mock())
            with patch.object(p,'stage_original_voices'):
                with self.assertRaisesRegex(RuntimeError,'оригинальный голос'):
                    p.stage_voice(m,session,[1],lambda _:None)
            session.submit_task.assert_not_called()

    def test_editor_override_saves_and_invalidates_old_dub(self):
        with tempfile.TemporaryDirectory() as folder:
            m=p.Manifest(folder)
            sample=Path(folder)/'voice.wav';sample.touch()
            m.data['voices']={'A':dict(name='Анна',sample=str(sample)),'B':dict(name='Борис',sample=str(sample))}
            m.data['scenes']=[dict(id=1,start=0,end=2,length=2,ru=['Привет'],dub_audio='old',dubbed_clip='old',segments=[
                dict(start=0,end=2,text='Hello',speaker='A',original_voice_sample=str(sample),overlapping_speakers=['A','B'])])]
            p.assign_line_voice(m,'1:1','B')
            self.assertNotIn('dub_audio',m.data['scenes'][0])
            self.assertIn("data-voice='B' data-start",editor.render(m))
            self.assertEqual(p.Manifest(folder).data['scenes'][0]['segments'][0]['voice_override'],'B')

    def voices_of(self,*hertz,per=14):
        """Artificial prints: people differ by direction, their lines by noise."""
        random=np.random.default_rng(1)
        people=random.normal(size=(len(hertz),64));owner=np.repeat(range(len(hertz)),per)
        return people[owner]+random.normal(size=(len(owner),64))*.9,np.full(len(owner),1.5),np.array(hertz,float)[owner]*random.uniform(.93,1.07,len(owner)),owner

    def test_child_and_mother_are_two_people(self):
        prints,seconds,hertz,owner=self.voices_of(290,185)
        labels,sure,_,middles,ids=speakers.recognise(prints,seconds,hertz,2)
        self.assertEqual(len({(a,b) for a,b in zip(owner,labels)}),2)
        names=speakers.aliases({i:speakers.kind(m) for i,m in enumerate(middles)})
        self.assertEqual(set(names.values()),{'Ребёнок','Женщина'})
        self.assertEqual(speakers.aliases({'a':'ж','b':'ж','c':'м'}),{'a':'Женщина 1','b':'Женщина 2','c':'Мужчина'})

    def test_manual_choices_lead_the_next_analysis(self):
        prints,seconds,hertz,owner=self.voices_of(290,185)
        labels,*_=speakers.recognise(prints,seconds,hertz,2,fixed={0:1})
        self.assertEqual(set(labels[owner==0]),{1});self.assertEqual(set(labels[owner==1]),{0})
        labels,*_=speakers.recognise(prints,seconds,hertz,2,fixed={0:1,1:1,20:1})
        self.assertEqual(labels[20],1);self.assertEqual(set(labels[owner==1][:5]),{0})
        three=speakers.recognise(prints,seconds,hertz,2,fixed={3:2})[0]
        self.assertEqual(three[3],2)

    def test_number_of_voices_is_found_without_being_told(self):
        for hertz in ([210],[120,215],[120,215,300],[110,125,190,215,300],[100,110,120,130,190,200,210,300]):
            prints,seconds,hz,owner=self.voices_of(*hertz)
            labels,*_,ids=speakers.recognise(prints,seconds,hz)
            self.assertEqual(len(ids),len(hertz));self.assertEqual(len({(a,b) for a,b in zip(owner,labels)}),len(hertz))
        # A part with one person and a part with three; somebody with two lines counts, noise does not.
        prints,seconds,hz,owner=self.voices_of(120,215,300)
        keep=np.where((owner<2)|(np.arange(len(owner))>=len(owner)-2))[0]
        self.assertEqual(len(speakers.recognise(prints[keep],seconds[keep]+.5,hz[keep])[-1]),3)
        noise=np.random.default_rng(5).normal(size=(4,64))
        self.assertEqual(len(speakers.recognise(np.concatenate([prints,noise]),[*seconds,*[1.3]*4],[*hz,*[0]*4])[-1]),3)
        self.assertEqual(len(speakers.recognise(prints[:1],[.4],[0])[-1]),1)

    def test_what_the_user_said_about_voices_wins_over_the_count(self):
        prints,seconds,hz,owner=self.voices_of(210,120)
        same=speakers.recognise(prints,seconds,hz,fixed={i:0 for i in range(len(owner))})
        self.assertEqual(set(same[0]),{0});self.assertEqual(list(same[-1]),[0])
        lone=speakers.recognise(prints[owner==0],seconds[owner==0],hz[owner==0],fixed={0:3,1:3,2:3,3:0,4:0,5:0})
        self.assertEqual(set(lone[-1]),{0,3});self.assertEqual([lone[0][0],lone[0][3]],[3,0])
        former=speakers.recognise(prints,seconds,hz,former={i:4 for i in np.where(owner==1)[0]})
        self.assertEqual({int(x) for x in former[0][owner==1]},{4});self.assertEqual({int(x) for x in former[0][owner==0]},{0})

    def test_doubtful_line_goes_to_somebody_who_talks_nearby(self):
        prints,seconds,hz,owner=self.voices_of(210,215,220)
        unit=lambda who:prints[owner==who].mean(0)/np.linalg.norm(prints[owner==who].mean(0));between=unit(0)+unit(1)
        prints=np.concatenate([prints,[between]]);seconds=[*seconds,.5];hz=[*hz,0]
        for near in (0,1):
            starts=[*(owner!=near)*1000+np.arange(len(owner))%14*2,14]
            labels,sure,*_=speakers.recognise(prints,seconds,hz,starts=starts)
            self.assertEqual(labels[-1],labels[near*14])

    def test_one_person_found_twice_can_be_joined(self):
        with tempfile.TemporaryDirectory() as folder:
            sample=Path(folder)/'a.wav';sample.write_bytes(b'x')
            m=p.Manifest(folder)
            m.data['voices']={f'SPEAKER_0{i}':dict(name=f'Женщина {i}',sample=str(sample) if i==1 else '') for i in (1,2,3)}
            m.data['scenes']=[dict(id=1,start=0,end=6,length=6,ru=['а','б','в'],dub_audio='old',segments=[
                dict(start=2*i,end=2*i+1,text='x',speaker=f'SPEAKER_0{i+1}') for i in range(3)])]
            m.save();self.assertIn('Голосов в видео: <b>3</b>',editor.render(m))
            message=json.dumps(dict(n=1,stamp=editor.stamp(m),actions=[dict(type='merge',voice='SPEAKER_02',into='SPEAKER_01',seq=1)]))
            for _ in range(2):answer,words=editor.apply(m,message)
            self.assertTrue(answer['redraw']);saved=p.Manifest(folder);line=saved.data['scenes'][0]['segments'][1]
            self.assertEqual((editor.voice_of(saved.data['scenes'][0],line),line['speaker'],line['original_voice_sample']),('SPEAKER_01','SPEAKER_01',str(sample)))
            self.assertEqual([bool(g.get('voice_checked')) for g in saved.data['scenes'][0]['segments']],[True,True,False])
            self.assertNotIn('SPEAKER_02',saved.data['voices']);self.assertNotIn('dub_audio',saved.data['scenes'][0])
            self.assertIn('Голосов в видео: <b>2</b>',editor.render(saved))

    def test_line_shared_by_two_people_is_cut_between_sentences(self):
        words=[dict(word=' Alle?',start=0.,end=.6),dict(word=' Ja,',start=.7,end=1.1),dict(word=' alle.',start=1.15,end=1.6)]
        line=dict(start=0.,end=1.6,text='Alle? Ja, alle.',words=words)
        groups=speakers.pieces(line);self.assertEqual(len(groups),3)
        parts=speakers.split(line,groups,[0,1,1],[.4,.3,.3])
        self.assertEqual([x['text'] for x in parts],['Alle?','Ja, alle.'])
        self.assertEqual(speakers.split(line,groups,[0,1,1],[.4,.05,.05]),[line])

    def test_pause_inside_a_sentence_is_not_a_new_person(self):
        words=[dict(word=' Was',start=0.,end=.4),dict(word=' haben',start=.9,end=1.2),dict(word=' die?',start=1.2,end=1.6)]
        self.assertEqual(len(speakers.pieces(dict(words=words))),1)

    def test_table_changes_are_saved_once_and_old_ones_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            m=p.Manifest(folder)
            m.data['voices']={'SPEAKER_01':dict(name='Женщина',sample=''),'SPEAKER_02':dict(name='Ребёнок',sample='')}
            m.data['scenes']=[dict(id=1,start=0,end=4,length=4,ru=['Мама?','Да.'],dub_audio='old',segments=[
                dict(start=0,end=1,text='<Mama>?',speaker='SPEAKER_01',voice_assignment_warning='?'),dict(start=2,end=3,text='Ja.',speaker='SPEAKER_01')])]
            m.save()
            self.assertIn('&lt;Mama&gt;',editor.render(m));self.assertIn('после шага 1',editor.render())
            send=lambda *actions,stamp=editor.stamp(m):editor.apply(m,json.dumps(dict(n=1,stamp=stamp,actions=[dict(a,seq=i+1) for i,a in enumerate(actions)])))
            changes=(dict(type='voice',keys=['1:1'],voice='SPEAKER_02'),dict(type='name',voice='SPEAKER_02',name='Крисси'),dict(type='text',key='1:2',text='Да,\nконечно.'),
                     dict(type='take',key='1:2',take=1),dict(type='person',voice='SPEAKER_03',name='Отец'))
            for _ in range(2):answer,words=send(*changes)  # the page may repeat itself
            self.assertEqual(answer['done'],5);self.assertTrue(answer['redraw'])
            saved=p.Manifest(folder);scene=saved.data['scenes'][0]
            self.assertEqual((scene['segments'][0]['voice_override'],scene['ru'][1],scene['segments'][1]['tts_revision']),('SPEAKER_02','Да, конечно.',1))
            self.assertNotIn('dub_audio',scene);self.assertNotIn('voice_assignment_warning',scene['segments'][0])
            self.assertEqual([v['name'] for v in p.available_voices(saved).values()],['Женщина','Крисси','Отец'])
            self.assertTrue(send(changes[0],stamp='old')[0]['stale'])
            self.assertEqual(editor.apply(m,''),(None,''))
            with self.assertRaises(ValueError):send(dict(type='voice',keys=['1:1'],voice='NOBODY'))

    def test_edit_during_a_task_waits(self):
        app=ui.SceneStudioPlugin()
        with p.WORK_LOCK:
            answer=json.loads(app.edit_lines('v.mp4',json.dumps(dict(n=7,stamp='x',actions=[dict(type='text',key='1:1',text='a',seq=1)])))[0])
        self.assertEqual(answer,{'n':7,'busy':True})

    def test_sample_follows_the_lines_given_to_a_person(self):
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder);rate=24000;time=np.arange(rate*8)/rate
            sound=np.where(time<4,np.sin(2*np.pi*190*time),np.sin(2*np.pi*300*time)).astype('float32')*.3
            source=folder/'source.wav';sf.write(source,sound,rate)
            m=p.Manifest(folder);old=folder/'old.wav';sf.write(old,sound[:rate*3],rate)
            m.data.update(source=str(source),probe=dict(duration=8.))
            m.data['voices']={'SPEAKER_01':dict(name='Женщина',sample=str(old),source_intervals=[[0,3]]),'SPEAKER_02':dict(name='Ребёнок',sample=str(old),source_intervals=[[0,3]]),
                              'SPEAKER_03':dict(name='Никто',sample='',added=True)}
            m.data['scenes']=[dict(id=1,start=0,end=8,length=8,ru=['а','б'],segments=[dict(start=0,end=3.5,text='a',speaker='SPEAKER_01'),
                dict(start=4.5,end=7.5,text='b',speaker='SPEAKER_01',voice_override='SPEAKER_02')])]
            rebuild_samples(m,lambda _:None)
            voices=m.data['voices']
            self.assertEqual(voices['SPEAKER_01']['sample'],str(old))
            self.assertEqual(voices['SPEAKER_02']['source_intervals'],[[4.5,7.5]])
            self.assertAlmostEqual(speakers.pitch(sf.read(voices['SPEAKER_02']['sample'],dtype='float32')[0],rate),300,delta=8)
            self.assertEqual(voices['SPEAKER_02']['kind'],'д');self.assertEqual(voices['SPEAKER_03']['sample'],'')


if __name__=='__main__':unittest.main()
