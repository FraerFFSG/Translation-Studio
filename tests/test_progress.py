"""The progress panel: stages, time estimates learned from real runs, and the options offered next."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from plugins.scene_studio import plugin as ui
from plugins.scene_studio.studio import pipeline as p,progress as g
from plugins.scene_studio.studio.progress import Stage,Tracker


class Clock:
    def __init__(self):self.now=1000.
    def __enter__(self):
        self.tmp=tempfile.TemporaryDirectory()
        import time
        fake=SimpleNamespace(monotonic=lambda:self.now,time=lambda:1.8e9+self.now,strftime=time.strftime,localtime=time.localtime)
        self.patches=[patch.object(g,'time',fake),patch.object(g,'TIMING_PATH',Path(self.tmp.name)/'timing.json')]
        for item in self.patches:item.start()
        return self
    def __exit__(self,*_):
        for item in self.patches:item.stop()
        self.tmp.cleanup()


class TrackerTests(unittest.TestCase):
    def test_log_lines_become_counts(self):
        with Clock() as clock:
            for kind,line,share,count in (
                    ('asr','Речь: 97.4/203.7 с; реплик 15.',.478,'1:37 из 3:23'),
                    ('people','Персонажи: готово 0/1 сцен; анализирую сцену 1…',0,'0 из 1 сцены'),
                    ('translate','Перевод: готово 4/136 реплик; S01, реплики 5–8…',4/136,'4 из 136 реплик'),
                    ('tts','Озвучка S01: готово 3/13 новых реплик',3/13,'3 из 13 реплик'),
                    ('lipsync','MuseTalk S01: готово 173/1531 кадров; 7.9 кадр/с.',173/1531,'173 из 1531 кадра'),
                    ('frames','Стадия 6а: кадр для сцены 1 окно 2/8 (1/3)…',1/8,'2 из 8 фрагментов')):
                t=Tracker('Тест',[Stage(kind,10)])
                t.stage(kind);t.message(line)
                self.assertAlmostEqual(t.current.fraction,share,places=2,msg=line)
                self.assertEqual(t.current.count,count)

    def test_window_percent_and_several_scenes(self):
        with Clock():
            t=Tracker('Тест',[Stage('infinitetalk',4,parts={1:1,2:3})])
            t.stage('infinitetalk')
            t.message('Липсинк S1: окно 1/1 уже готово.')
            self.assertAlmostEqual(t.current.fraction,.25)
            t.message('Стадия 7б: сцена 2, окно 2/3 (2/2)…')
            t.message('Липсинк S2 окно 2: Denoising | 5s / 10s 50%')
            self.assertAlmostEqual(t.current.fraction,.625)
            self.assertIn('сцена 2 из 2',t.current.count)

    def test_estimate_follows_the_measured_speed_not_the_model_loading(self):
        with Clock() as clock:
            t=Tracker('Тест',[Stage('tts',20,parts={1:20})])
            t.stage('tts');t.message('Озвучка S01: синтезирую 0/20 новых реплик…')
            clock.now+=60  # a slow first load
            for i in range(1,11):
                t.message(f'Озвучка S01: готово {i}/20 новых реплик');clock.now+=2;t.snapshot()
            self.assertAlmostEqual(t.current.remaining(clock.now),18,delta=2)
            self.assertLess(t.snapshot()['left'],30)

    def test_percent_never_goes_back_and_stays_below_100_until_done(self):
        with Clock() as clock:
            t=Tracker('Тест',[Stage('normalize',60),Stage('asr',60)])
            t.stage('normalize');seen=[]
            for _ in range(80):
                clock.now+=1;seen.append(t.snapshot()['percent'])
            t.stage('asr')
            for _ in range(200):
                clock.now+=1;seen.append(t.snapshot()['percent'])
            self.assertEqual(seen,sorted(seen))
            self.assertLessEqual(seen[-1],99)
            t.finish_with('done','ok')
            self.assertEqual(t.snapshot()['percent'],100)

    def test_real_runs_correct_the_next_estimate_but_downloads_do_not(self):
        with Clock() as clock:
            before,_=g.predict('tts',10)
            for _ in range(3):
                t=Tracker('Тест',[Stage('tts',10)]);t.stage('tts');clock.now+=2*before;t.finish_with('done')
            self.assertAlmostEqual(g.predict('tts',10)[0],2*before,delta=.1)
            self.assertAlmostEqual(g.predict('tts',10,'другая модель')[0],before)
            t=Tracker('Тест',[Stage('asr',10)]);t.stage('asr');t.message('Загрузка model.bin: блок 1, 32 МБ.');clock.now+=900
            self.assertIn('Скачиваю модель',t.render())
            t.finish_with('done')
            t=Tracker('Тест',[Stage('asr',10)]);t.stage('asr');clock.now+=900;t.finish_with('stopped')
            self.assertNotIn('asr:',g._history())
            self.assertFalse(g.predict('motion',3)[1])

    def test_panel_shows_stage_time_and_state(self):
        with Clock() as clock:
            t=Tracker('Шаг 2',[Stage('voices',60,cached=True),Stage('tts',10),Stage('assemble',60)])
            t.stage('tts');clock.now+=10
            html=t.render()
            for text in ('Шаг 2','Прошло','Осталось','Закончится','уже готово','Озвучка реплик','Сборка фильма'):self.assertIn(text,html)
            self.assertNotIn('Нет новостей',html)
            clock.now+=400
            self.assertIn('Нет новостей',t.render())
            t.stopping();self.assertIn('Останавливаю',t.render())
            t.finish_with('stopped','Готовое <b>сохранено</b>')
            html=t.render()
            self.assertIn('прервано',html);self.assertIn('не выполнено',html);self.assertIn('&lt;b&gt;',html)

    def test_finished_panel_is_compact_and_explains_skipped_work(self):
        with Clock() as clock:
            t=Tracker('Шаг 1',[Stage('asr',60),Stage('review',60),Stage('translate',10)])
            t.stage('asr');clock.now+=20
            t.stage('review');clock.now+=1;t.message('Сомнительных реплик нет; повторная загрузка модели не требуется.')
            self.assertIn('не понадобилось',t.render())
            t.stage('translate');clock.now+=5;t.finish_with('done','Переведено реплик: 10.')
            html=t.render('<i>дальше</i>')
            self.assertNotIn('<ol',html);self.assertIn('Распознавание речи 0:20',html);self.assertIn('дальше',html)
            self.assertNotIn('review:',g._history())

    def test_readable_durations(self):
        self.assertEqual([g.duration(x,True) for x in (0,7,63,130,1804,4000)],['1 с','7 с','1 мин 05 с','2 мин 10 с','30 мин','1 ч 07 мин'])
        self.assertEqual((g.clock(83),g.clock(3725)),('1:23','1:02:05'))


class NextStepTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.folder=Path(self.tmp.name)
        self.m=p.Manifest(self.folder)
        self.m.data['probe']=dict(duration=300.,fps=25.,width=640,height=360)
        self.patch=patch.object(p,'project_dir_for',return_value=self.folder);self.patch.start()
    def tearDown(self):
        self.patch.stop();self.tmp.cleanup()

    def names(self):
        self.m.save()
        steps=ui.next_steps('video.mp4')
        self.assertEqual(sum(bool(s[3]) for s in steps),1,steps)
        return [s[0] for s in steps],next(s[0] for s in steps if s[3])

    def test_options_follow_the_project(self):
        self.assertIn('Загрузите видео',ui.next_steps(None)[0][0])
        names,best=self.names()
        self.assertEqual(best,'Сделать всё сразу');self.assertTrue(any(n.startswith('1 ·') for n in names));self.assertIn('Сначала попробовать на фрагменте',names)
        scene=dict(id=1,start=0.,end=300.,length=300.,segments=[dict(start=0.,end=2.,text='Hi')])
        self.m.data['scenes']=[scene]
        self.assertTrue(self.names()[1].startswith('1 ·'))
        scene.update(ru=['Привет'],ru_done=True)
        names,best=self.names()
        self.assertEqual(best,'Проверьте перевод в таблице');self.assertTrue(any(n.startswith('2 ·') for n in names))
        film=self.folder/'film.mp4';film.touch()
        self.m.data['assembled']=str(film);self.m.data['assembled_lipsync']=True
        scene['speech_lines']={'0.000:2.000':dict(tempo=1.2)};scene['dub_audio']='x'
        names,best=self.names()
        self.assertEqual(best,'Посмотрите фильм');self.assertNotIn('Добавить синхронизацию губ',names)
        scene['speech_lines']['0.000:2.000']['tempo']=1.9
        self.assertIn('Сократите',self.names()[1])
        self.m.data.pop('assembled')
        self.assertTrue(self.names()[1].startswith('2 ·'))
        scene.update(segments=[],ru=[])
        self.assertEqual(self.names()[1],'Заменить персонажа')

    def test_only_the_useful_button_stands_out(self):
        look=lambda:[u['variant'] for u in ui.SceneStudioPlugin.refresh_dashboard('video.mp4')[1:]]
        self.m.save();self.assertEqual(look(),['secondary','secondary','primary'])
        self.m.data['scenes']=[dict(id=1,start=0.,end=9.,length=9.,ru=['a'],ru_done=True,segments=[dict(start=0,end=1,text='x')])]
        self.m.save();self.assertEqual(look(),['secondary','primary','secondary'])
        film=self.folder/'film.mp4';film.touch();self.m.data['assembled']=str(film)
        self.m.save();self.assertEqual(look(),['secondary']*3)

    def test_plan_counts_only_the_missing_work(self):
        self.m.mark('normalize')
        plan={s.kind:s for s in ui.plan_prepare(self.m,'video.mp4')}
        self.assertEqual((plan['normalize'].state,plan['asr'].state),('cached','todo'))
        self.assertGreater(plan['translate'].units,50)
        self.m.data['scenes']=[dict(id=i,start=0.,end=10.,length=10.,ru=['a','b',''],ru_done=True,segments=[
            dict(start=j,end=j+1,text='x') for j in range(3)]) for i in (1,2)]
        plan={s.kind:s for s in ui.plan_dub(self.m,[1,2],True)}
        self.assertEqual(plan['tts'].parts,{1:2,2:2})
        self.assertEqual(plan['lipsync'].units,20)
        self.assertIn('voices',plan)

    def test_task_survives_a_closed_page_unless_it_needs_the_queue(self):
        import threading,time
        for kind,survives in (('translate',True),('tts',True),('motion',False)):
            app=ui.SceneStudioPlugin();gate=threading.Event();self.m.save()
            def work(log):
                log.stage(kind)
                while not gate.wait(.05):log('идёт')
            with patch.object(g,'TIMING_PATH',self.folder/'timing.json'),patch.object(app,'project_video',return_value='video.mp4'):
                task=app._task(self.folder,'Тест',[Stage(kind,1)],work,lambda:'Итог')
                next(task);time.sleep(.3);task.close()
                self.assertEqual(p.WORK_LOCK.locked(),survives)
                if survives:
                    page=app.follow();self.assertEqual(next(page)[0],'video.mp4')
                    self.assertIn('Осталось',next(page)[1])
                    gate.set();last=list(page)[-1][1]
                    self.assertIn('Итог',last);self.assertIn('Что дальше',last)
                else:
                    self.assertIn('Страница была закрыта',list(app.follow())[-1][1])
                self.assertFalse(p.WORK_LOCK.locked())
                self.assertEqual(len(list(app.follow())),1)  # shown once, a later page starts clean
            p.CANCEL.clear()

    def test_finished_task_ends_with_result_and_options(self):
        app=ui.SceneStudioPlugin()
        with ui.gr.Blocks() as blocks:
            app.state=ui.gr.State({})
            def run_assemble(video):
                def work(log):
                    log.stage('assemble');log('Собираю фильм…')
                yield from app._task(self.folder,'Сборка',[Stage('assemble',5)],work,'Фильм собран')
            app.run_assemble=run_assemble;app.create_ui()
        fn=next(f.fn for f in blocks.fns.values() if getattr(f.fn,'__name__','')=='wrapped'
                and f.fn.__closure__[f.fn.__code__.co_freevars.index('fn')].cell_contents is run_assemble)
        self.m.save()
        with patch.object(g,'TIMING_PATH',self.folder/'timing.json'):frames=list(fn('video.mp4'))
        self.assertTrue(any('Осталось' in str(f[-2]) for f in frames))
        self.assertIn('Фильм собран',frames[-1][-2]);self.assertIn('Что дальше',frames[-1][-2]);self.assertIn('✅',frames[-1][-1]['value'])


if __name__=='__main__':unittest.main()
