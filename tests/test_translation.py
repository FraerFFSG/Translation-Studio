"""Interrupted answers must not discard translated lines or accept a cut tail."""
import sys
import tempfile
import subprocess
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from plugins.scene_studio.studio import pipeline as p
from plugins.scene_studio.studio.models import TranslationResponseError,parse_translation_response,validate_russian_lines


def project(folder,count=5):
    m=p.Manifest(folder)
    m.data['scenes']=[dict(id=1,start=0,end=count,length=count,segments=[
        dict(start=i,end=i+1,text=f'Hello world {i}') for i in range(count)])]
    m.save()
    return m


class TranslationTests(unittest.TestCase):
    def tearDown(self):p.CANCEL.clear()

    def test_interrupted_cyrillic_tail_is_rejected(self):
        with self.assertRaises(TranslationResponseError) as context:
            parse_translation_response(['Hello world','Good morning'],'1| Привет, мир.\n2| Доброе ут',complete=False)
        self.assertEqual(context.exception.partial,['Привет, мир.',''])

    def test_copied_english_inside_russian_is_rejected_but_names_remain(self):
        with self.assertRaises(TranslationResponseError):
            validate_russian_lines(["Oh, it's green! We're good!"],['О, это green! Мы good!'])
        self.assertEqual(validate_russian_lines(['We are in Olympia, using LTE'],['Мы в Olympia, используем LTE']),['Мы в Olympia, используем LTE'])

    def test_name_written_in_lower_case_by_the_recogniser_is_accepted(self):
        self.assertEqual(validate_russian_lines(['I was doing only fans.'],['Я вела OnlyFans.']),['Я вела OnlyFans.'])
        with self.assertRaises(TranslationResponseError):validate_russian_lines(['Caleb, thank you.'],['Кэleb, спасибо.'])

    def test_a_woman_speaks_of_herself_as_a_woman(self):
        from plugins.scene_studio.studio.acceleration import feminine
        for before,after in (('Рад, что ты здесь.','Рада, что ты здесь.'),('если я ещё не упомянул это','если я ещё не упомянула это'),('Я нашёл магазин, я должен был','Я нашла магазин, я должна был'),
                             ('Я испугался','Я испугалась'),('я завёл собаку','я завела собаку'),('Я не смог прийти','Я не смогла прийти'),
                             ('Он сказал, что рад','Он сказал, что рад'),('Я купила это','Я купила это'),('Я думаю, он устал','Я думаю, он устал'),('Радость моя','Радость моя')):
            self.assertEqual(feminine(before),after)

    def test_dash_is_not_a_translation(self):
        with self.assertRaises(TranslationResponseError) as context:parse_translation_response(['So.','0,5?'],'1| —\n2| — Половина?')
        self.assertEqual(context.exception.partial,['','Половина?'])

    def test_foreign_script_is_rejected(self):
        with self.assertRaises(TranslationResponseError):
            validate_russian_lines(["Yay, we're live."],['Отлично, мы в直播.'])

    def test_every_sentence_reaches_the_sentence_model(self):
        from plugins.scene_studio.studio.acceleration import split_sentences,tidy_sentence
        self.assertEqual(split_sentences("What's up, Jay? Happy you guys are here."),["What's up, Jay?",'Happy you guys are here.'])
        self.assertEqual(split_sentences('Mr. Smith is here. Hi!'),['Mr. Smith is here.','Hi!'])
        self.assertEqual(split_sentences('no punctuation'),['no punctuation'])
        self.assertEqual(tidy_sentence("That's good.",'- Хорошо. - Хорошо.'),'Хорошо.')
        self.assertEqual(tidy_sentence('But','Но ...'),'Но...')
        self.assertEqual(tidy_sentence("What's up?",'Что случилось? Что случилось?'),'Что случилось?')
        self.assertEqual(tidy_sentence('No.','Нет, нет, нет.'),'Нет.')
        self.assertEqual(tidy_sentence('No, no, no.','Нет, нет, нет.'),'Нет, нет, нет.')
        self.assertEqual(tidy_sentence('Twenty-five.','Двадцать пять - много.'),'Двадцать пять - много.')

    def test_missing_line_keeps_valid_siblings(self):
        with self.assertRaises(TranslationResponseError) as context:
            parse_translation_response(['Hello world','Good morning','See you soon'],'1| Привет, мир.\n3| До встречи!')
        self.assertEqual(context.exception.partial,['Привет, мир.','','До встречи!'])

    def test_retry_only_missing_line_then_resume_after_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            m=project(folder)
            calls=[]
            class Broken:
                def translate_lines(self,lines):
                    calls.append(lines)
                    if len(lines)>1:raise TranslationResponseError('cut',['Привет, мир.']+['']*(len(lines)-1))
                    raise TranslationResponseError('cut',[''])
            p.stage_translate(m,Broken(),[1],lambda _:None)
            loaded=p.Manifest(folder)
            self.assertEqual(loaded.data['scenes'][0]['ru'],['Привет, мир.','','','',''])
            self.assertEqual(p.translation_leftovers(loaded,[1]),4)
            self.assertEqual(p.editor_rows(loaded)[1][5],p.UNTRANSLATED)
            self.assertFalse(loaded.data['scenes'][0]['ru_done'])
            resumed=[]
            class Good:
                def translate_lines(self,lines):
                    resumed.extend(lines)
                    return ['Добрый день.']*len(lines)
            p.stage_translate(loaded,Good(),[1],lambda _:None)
            self.assertNotIn('Hello world 0',resumed)
            self.assertEqual(p.translation_leftovers(loaded,[1]),0)
            self.assertTrue(loaded.data['scenes'][0]['ru_done'])
            self.assertEqual(len(p.translation_rows(loaded)),5)
            self.assertIn('Привет, мир.',(Path(folder)/'translation_ru.srt').read_text(encoding='utf-8'))

    def test_one_stubborn_line_never_stops_the_film(self):
        with tempfile.TemporaryDirectory() as folder:
            m=project(folder,9)
            m.data['scenes'][0]['segments'][5]['text']='We are topless by the way'
            class Sentence:  # leaves the unknown word in Latin, as NLLB did
                def translate_lines(self,lines):
                    return validate_russian_lines(lines,['Мы, кстати, topless' if 'topless' in line else 'Привет.' for line in lines])
            p.stage_translate(m,Sentence(),[1],lambda _:None)
            scene=p.Manifest(folder).data['scenes'][0]
            self.assertEqual(scene['ru'],['Привет.']*5+['Мы, кстати, topless']+['Привет.']*3)
            self.assertIn(p.WEAK_TRANSLATION,p.editor_rows(m)[5][5])
            asked=[]
            class Better:
                uses_gender=True
                def set_context(self,**kw):self.remark=kw.get('remark','')
                def translate_lines(self,lines):
                    asked.extend(lines)
                    return ['Мы, кстати, топлес']
            p.stage_translate(m,Better(),[1],lambda _:None,'weak')
            self.assertEqual(asked,['We are topless by the way'])
            self.assertEqual(p.Manifest(folder).data['scenes'][0]['ru'][5],'Мы, кстати, топлес')
            self.assertEqual(p.translation_leftovers(m,[1]),0)

    def test_retry_names_the_words_left_in_english(self):
        with tempfile.TemporaryDirectory() as folder:
            m=project(folder,1)
            m.data['scenes'][0]['segments'][0]['text']='We are topless'
            remarks=[]
            class Model:
                def set_context(self,**kw):remarks.append(kw.get('remark',''))
                def translate_lines(self,lines):
                    return validate_russian_lines(lines,['Мы топлес' if remarks[-1] else 'Мы topless'])
            p.stage_translate(m,Model(),[1],lambda _:None)
            self.assertIn('topless',remarks[1])
            self.assertEqual(m.data['scenes'][0]['ru'],['Мы топлес'])

    def test_a_model_that_translates_nothing_is_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            m=project(folder,9)
            class Broken:
                def translate_lines(self,lines):raise TranslationResponseError('cut',['']*len(lines))
            with self.assertRaisesRegex(RuntimeError,'Выберите другой'):p.stage_translate(m,Broken(),[1],lambda _:None)

    def test_translating_again_keeps_the_old_text_until_the_new_one(self):
        with tempfile.TemporaryDirectory() as folder:
            m=project(folder,9)
            m.data['scenes'][0].update(ru=['Старое.']*9,ru_done=True)
            class Model:
                def translate_lines(self,lines):
                    p.CANCEL.set()
                    return ['Новое.']*len(lines)
            with self.assertRaises(p.TaskCancelled):p.stage_translate(m,Model(),[1],lambda _:None,'all')
            self.assertEqual(p.Manifest(folder).data['scenes'][0]['ru'],['Новое.']*4+['Старое.']*5)

    def test_an_edit_settles_a_marked_line(self):
        with tempfile.TemporaryDirectory() as folder:
            m=project(folder,2)
            m.data['scenes'][0].update(ru=['','Привет.'],ru_done=False)
            m.data['scenes'][0]['segments'][0]['translation_warning']=p.UNTRANSLATED
            m.save()
            rows=p.editor_rows(m)
            rows[0][4]='Здравствуй.'
            p.save_editor_rows(m,rows)
            self.assertEqual(p.translation_leftovers(p.Manifest(folder),[1]),0)

    def test_worker_error_is_one_readable_sentence(self):
        from plugins.scene_studio.studio.worker_runner import reason
        self.assertEqual(reason(['Traceback (most recent call last):','  File "x.py", line 1, in main','    raise RuntimeError(x)','RuntimeError: Модель не найдена.'],1),'Модель не найдена.')
        self.assertIn('видеопамяти',reason(['torch.OutOfMemoryError: CUDA out of memory. Tried'],1))
        self.assertIn('код 5',reason([],5))

    def test_long_lines_are_not_packed_into_one_request(self):
        with tempfile.TemporaryDirectory() as folder:
            m=project(folder,3)
            for segment in m.data['scenes'][0]['segments']:segment['text']='A long sentence. '*30
            calls=[]
            class Model:
                def translate_lines(self,lines):
                    calls.append(len(lines))
                    return ['Длинная реплика.']*len(lines)
            p.stage_translate(m,Model(),[1],lambda _:None)
            self.assertEqual(calls,[1,1,1])

    def test_cancel_keeps_completed_block(self):
        with tempfile.TemporaryDirectory() as folder:
            m=project(folder)
            class Model:
                def translate_lines(self,lines):
                    p.CANCEL.set()
                    return ['Добрый день.']*len(lines)
            with self.assertRaises(p.TaskCancelled):p.stage_translate(m,Model(),[1],lambda _:None)
            saved=p.Manifest(folder).data['scenes'][0]
            self.assertEqual(saved['ru'],['Добрый день.']*4+[''])
            self.assertFalse(saved['ru_done'])

    def test_cancel_terminates_translation_process(self):
        from plugins.scene_studio.studio import worker_runner
        original=subprocess.Popen
        children=[]
        def launch(*args,**kwargs):
            child=original([sys.executable,'-c','import time; time.sleep(30)'],**kwargs)
            children.append(child)
            return child
        timer=threading.Timer(.5,p.CANCEL.set)
        timer.start()
        started=time.monotonic()
        try:
            with tempfile.TemporaryDirectory() as folder,patch.object(worker_runner.subprocess,'Popen',side_effect=launch):
                with self.assertRaises(p.TaskCancelled):worker_runner.run('translation_worker.py',folder,lambda _:None)
            self.assertIsNotNone(children[0].poll())
            self.assertLess(time.monotonic()-started,5)
        finally:timer.cancel()


if __name__=='__main__':unittest.main()
