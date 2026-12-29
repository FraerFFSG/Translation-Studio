"""«Сделать всё сразу»: from a new video to the film, the best variants without the user, and what must never be touched."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from plugins.scene_studio.tests.fake_speech import Speech
from plugins.scene_studio import plugin as ui
from plugins.scene_studio.studio import editor,pipeline as p,progress,review

LINES=[('Work dog?','Рабочая собака?'),('Tablet point of sale.','Таблетка для плавания.'),('No way.','Непонятно.')]
BETTER={'Таблетка для плавания.':['Касса на планшете.','Планшет вместо кассы.'],'Непонятно.':['Быть не может!']}


class EverythingTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.addCleanup(p.CANCEL.clear)
        root=Path(self.tmp.name);self.folder=root/'project';self.outputs=root/'outputs';self.folder.mkdir();self.outputs.mkdir()
        self.video=root/'Мой фильм.mp4';self.calls=[];self.asked=[];self.trouble=None;self.speech=Speech()
        p.ff._run([p.ff.FFMPEG,'-y','-v','error','-f','lavfi','-i','testsrc2=s=320x240:r=25:d=9','-f','lavfi','-i','sine=d=9','-c:v','libx264','-g','50','-pix_fmt','yuv420p','-c:a','aac',str(self.video)])
        for change in (patch.object(p,'project_dir_for',lambda _:self.folder),patch.object(p,'import_needed',lambda _:False),patch.object(p,'OUTPUTS_DIR',self.outputs),patch.object(progress,'TIMING_PATH',root/'timing.json'),
                       patch.object(review,'SETTINGS',root/'settings.json'),patch.object(review,'load_key',lambda:'sk-test'),patch.object(ui,'run_worker',self.worker),
                       patch.object(p,'stage_background',lambda *a:None),patch.object(p,'stage_original_voices',self.voices),self.speech.patch()):
            change.start();self.addCleanup(change.stop)
        self.app=ui.SceneStudioPlugin()

    def voices(self,m,log,count=None,again=False):
        self.calls.append('voices');Speech.tone(self.folder/'voice.wav',2)
        m.data['voices']={'A':dict(name='Мужчина',kind='м',sample=str(self.folder/'voice.wav'))}
        for s in m.data['scenes']:
            for g in s['segments']:g.update(speaker='A',original_voice_sample=str(self.folder/'voice.wav'))
        m.mark('original_voices')

    def worker(self,script,folder,log,extra=(),timeout=0):
        name=script.split('_')[0];self.calls.append(name);m=p.Manifest(folder)
        if script=='asr_worker.py':
            if '--review' in extra:return
            m.data['segments']=[dict(start=3.*i,end=3.*i+2,text=t) for i,(t,_) in enumerate(self.lines)];m.data['language']='en';m.mark('transcribe')
        elif script=='translation_worker.py':
            known=dict(LINES)
            for s in m.data['scenes']:
                s['ru']=[(s.get('ru') or ['']*9)[i] or known[g['text']] for i,g in enumerate(s['segments'])];s['ru_done']=True
            m.save()
        else:
            if self.trouble:raise self.trouble
            self.assertIn('Мой фильм',extra);self.assertNotIn('sk-test',extra)
            def ask(messages,key):
                text=messages[1]['content'];self.asked.append(text);numbers={l.strip()[3:]:int(prev.split()[0]) for prev,l in zip(text.splitlines(),text.splitlines()[1:]) if l.startswith('   => ')}
                return json.dumps(dict(lines=[dict(n=numbers[was],kind='смысл',why='не то',options=o) for was,o in BETTER.items() if was in numbers]),ensure_ascii=False),10
            review.check(m,extra[1],set(),'sk-test',log,ask=ask,fresh='--fresh' in extra)
    lines=LINES

    def run_all(self,consent=True,**more):return list(self.app.run_all(str(self.video),'',{'gen':{}},'medium',.35,True,ui.COUNT_VOICES,consent=consent,**more))[-1][2]
    def ru(self):return [t for s in p.Manifest(self.folder).data['scenes'] for t in s['ru']]

    def test_one_button_from_a_new_video_to_the_film(self):
        words=self.run_all()
        self.assertEqual(self.calls,['asr','asr','voices','translation','review'])
        self.assertEqual(self.ru(),['Рабочая собака?','Касса на планшете.','Быть не может!']);self.assertEqual(self.speech.runs,[self.ru()])
        self.assertIn('Готовый фильм',words);self.assertIn('DeepSeek улучшил реплик: 2',words)
        self.assertEqual([f.suffix for f in self.outputs.iterdir()],['.mp4'])
        self.assertTrue(all(s.state in ('done','cached') for s in self.app.tracker.stages),[(s.kind,s.state) for s in self.app.tracker.stages])
        kinds=[s.kind for s in self.app.tracker.stages if s.kind!='background'];self.assertEqual(len(kinds),len(set(kinds)));self.assertLess(kinds.index('translate'),kinds.index('advice'));self.assertLess(kinds.index('advice'),kinds.index('tts'))
        self.calls.clear();self.run_all()  # once more: nothing is asked, spoken or written twice
        self.assertNotIn('review',self.calls);self.assertEqual(len(self.asked),1);self.assertEqual(len(self.speech.runs),1);self.assertEqual(len(list(self.outputs.iterdir())),1)

    def test_film_is_made_even_when_deepseek_fails_or_is_not_allowed(self):
        self.trouble=RuntimeError('На счёте DeepSeek закончились деньги.')
        words=self.run_all();self.assertIn('Готовый фильм',words);self.assertIn('закончились деньги',words);self.assertEqual(self.ru(),[b for _,b in LINES])
        self.trouble=None;self.calls.clear();words=self.run_all(consent=False);self.assertNotIn('review',self.calls);self.assertIn('не проверялся',words)

    def test_stop_during_the_check_stops_everything(self):
        self.trouble=p.TaskCancelled('стоп')
        with self.assertRaises(Exception):self.run_all()
        self.assertEqual(self.speech.runs,[]);self.assertEqual(list(self.outputs.iterdir()),[])

    def test_video_without_speech(self):
        self.lines=[];words=self.run_all();self.assertIn('Речь в видео не найдена',words);self.assertNotIn('review',self.calls)

    def send(self,n,**action):
        m=p.Manifest(self.folder);return editor.apply(m,json.dumps(dict(n=n,stamp=editor.stamp(m),actions=[dict(seq=n,**action)])))

    def test_own_words_stay_and_every_replacement_can_be_returned(self):
        self.run_all(consent=False);key=[f'{s["id"]}:{i+1}' for s in p.Manifest(self.folder).data['scenes'] for i in range(len(s['segments']))]
        self.send(1,type='text',key=key[2],text='Моя фраза.');BETTER['Моя фраза.']=['Чужая фраза.'];self.addCleanup(BETTER.pop,'Моя фраза.')
        self.worker('review_worker.py',self.folder,lambda _:None,['--title','Мой фильм'])  # a full check may doubt it
        page=editor.render(p.Manifest(self.folder));self.assertIn('Поставить лучшие варианты: 2',page)
        answer,words=self.send(2,type='best');self.assertTrue(answer['redraw']);self.assertIn('вариантов: 1',words);self.assertEqual(self.ru()[1:],['Касса на планшете.','Моя фраза.'])
        page=editor.render(p.Manifest(self.folder));self.assertIn('Было: «Таблетка для плавания.»',page);self.assertIn('Заменённые DeepSeek',page)
        self.assertIn('вариантов нет',self.send(3,type='best')[1])
        self.send(4,type='back',key=key[1]);self.assertEqual(self.ru()[1],'Таблетка для плавания.');self.assertNotIn('sl-was',editor.render(p.Manifest(self.folder)))
        asked=len(self.asked);self.run_all();self.assertEqual(self.ru()[1:],['Таблетка для плавания.','Моя фраза.']);self.assertEqual(len(self.asked),asked)

    def test_a_much_too_long_best_variant_gives_way(self):
        with patch.dict(BETTER,{'Непонятно.':['Да быть такого просто не может ни при каких обстоятельствах на свете!','Да ладно!']}):self.run_all()
        self.assertEqual(self.ru()[2],'Да ладно!')

    def test_consent_is_remembered(self):
        self.assertFalse(review.load_consent());self.app.keep_consent(True);self.assertTrue(review.load_consent())
        self.assertIn('DeepSeek проверит',next(s for s in ui.next_steps(str(self.video)) if s[0]=='Сделать всё сразу')[1])
        self.app.keep_consent(False);self.assertFalse(review.load_consent());review.SETTINGS.write_text('[]');self.assertFalse(review.load_consent())

    def test_only_one_button_stands_out(self):
        look=lambda:[b['variant'] for b in self.app.refresh_dashboard(str(self.video))[1:]]
        self.assertEqual(look(),['secondary','secondary','primary']);self.assertEqual([s[0] for s in ui.next_steps(str(self.video)) if s[3]],['Сделать всё сразу'])
        self.run_all();self.assertEqual(look()[2],'secondary')


if __name__=='__main__':unittest.main()
