"""Checking the translation: what is asked, what is accepted, what leaves the computer and what the buttons do. No real DeepSeek here."""
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler,HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from plugins.scene_studio.studio import editor,pipeline as p,review

LINES=[('Work dog?','Рабочая собака?'),('Tablet point of sale.','Таблетка для плавания.'),('No way.','Непонятно.')]


def project(folder,lines=LINES):
    m=p.Manifest(Path(folder))
    m.data.update(probe=dict(duration=60,fps=25,has_audio=True),voices={'A':{'name':'Мужчина','kind':'м','sample':''}},
                  scenes=[dict(id=1,start=0,end=3*len(lines),segments=[dict(start=3.*i,end=3.*i+2,text=a,speaker='A') for i,(a,_) in enumerate(lines)],ru=[b for _,b in lines],dub_audio='x')])
    m.save()
    return m


def answer(*items):return json.dumps({'lines':[dict(n=n,kind=kind,why='почему',options=options) for n,kind,options in items]},ensure_ascii=False)


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.m=project(self.tmp.name);self.sent=[]

    def check(self,raw,keys=(),m=None):
        replies=iter(raw if isinstance(raw,list) else [raw]*99)
        def ask(messages,key):self.sent.append(messages);return next(replies),100
        return review.check(m or self.m,'Роботы',set(keys),'sk-test',lambda _:None,ask=ask,workers=1)

    def test_only_doubtful_lines_get_variants_and_nothing_changes_by_itself(self):
        result=self.check(answer((2,'имя',['Касса на планшете.','«Планшет вместо кассы.»','Tablet POS'])))
        self.assertEqual((result['found'],result['checked'],result['tokens']),(1,3,100))
        scene=p.Manifest(self.m.folder).data['scenes'][0]
        self.assertEqual(scene['ru'],[b for _,b in LINES]);self.assertIn('dub_audio',scene)
        self.assertEqual(scene['segments'][1]['review']['options'],['Касса на планшете.','Планшет вместо кассы.'])
        self.assertNotIn('review',scene['segments'][0]);self.assertIn('Под вопросом реплик: 1 из 3',review.summary(self.m))
        text=self.sent[0][1]['content'];self.assertIn('2 [Мужчина, мужчина; до 34 знаков] Tablet point of sale.\n   => Таблетка для плавания.',text);self.assertIn('Проверь реплики 1–3',text)

    def test_variants_for_marked_lines_only(self):
        self.check(answer((1,'смысл',['Лишнее']),(3,'шутка',['Да ладно!','Быть не может!','Ни фига себе!','Четвёртый'])),keys=['1:3'])
        a,_,c=self.m.data['scenes'][0]['segments'];self.assertNotIn('review',a);self.assertEqual(len(c['review']['options']),3);self.assertIn('для реплик: 3',self.sent[0][1]['content'])

    def test_long_film_is_asked_in_parts_with_neighbours(self):
        (Path(self.tmp.name)/'long').mkdir();m=project(self.tmp.name+'/long',[(f'Line {i}',f'Реплика {i}') for i in range(120)]);self.check('{"lines":[]}',m=m)
        self.assertEqual(len(self.sent),5);middle=self.sent[2][1]['content'];self.assertIn('Проверь реплики 51–75',middle)
        self.assertIn('Line 20\n',middle);self.assertNotIn('Line 19\n',middle);self.assertIn('Line 104\n',middle);self.assertNotIn('Line 105\n',middle)

    def test_broken_answer_is_asked_again_once(self):
        self.assertEqual(self.check(['не json',answer((1,'калька',['Рабочий пёс?']))])['found'],1)
        self.assertEqual(self.check(['{"lines":','{}'])['failed'],3);self.assertIn('Не удалось проверить: 3',review.summary(self.m))

    def test_buttons_take_edit_and_keep(self):
        self.check(answer((1,'калька',['Рабочий пёс?']),(2,'имя',['Касса <b>на</b> планшете.'])))
        from plugins.scene_studio import plugin as ui
        with patch.object(p,'project_dir_for',lambda _:self.m.folder):self.assertIn('варианты перевода: 2',ui.next_steps('v.mp4')[0][0])
        page=editor.render(self.m);self.assertEqual(page.count("class='sl-advice'"),2);self.assertIn('Касса &lt;b&gt;на',page);self.assertIn('Есть варианты',p.editor_rows(self.m)[0][5])
        send=lambda n,**a:editor.apply(self.m,json.dumps(dict(n=n,stamp=editor.stamp(self.m),actions=[dict(seq=n,**a)])))
        send(1,type='text',key='1:1',text='Рабочий пёс?');send(2,type='keep',key='1:2')
        self.assertNotIn("class='sl-advice'",editor.render(self.m));self.assertEqual(self.m.data['scenes'][0]['ru'][:2],['Рабочий пёс?','Таблетка для плавания.'])
        self.sent.clear();self.check('{"lines":[]}');self.assertIn('Проверь реплики 1–3',self.sent[0][1]['content'])
        self.assertEqual(self.m.data['reviewed']['checked'],2)  # the confirmed line is not questioned again
        send(3,type='text',key='1:2',text='Касса');self.sent.clear();self.check('{"lines":[]}');self.assertEqual(self.m.data['reviewed']['checked'],3)

    def test_obvious_mistakes_are_seen_without_a_model(self):
        self.assertIn('буквы',review.quick('The X-Dog','Возможности X-Dого'));self.assertIn('длиннее',review.quick('Is he all in one?','Он '*40));self.assertIn('обрывок',review.quick('low-cost motors','-стоимость, моторы'))
        self.assertIn('короче',review.quick('a very long sentence about robots and their motors','Моторы'));self.assertIn('Род',review.quick('I bought it','Я купила','м'))
        for good in (('The B2 is here','B2 — здесь'),('Again.','Снова.'),('И','Пока')):self.assertEqual(review.quick(*good,'м'),'')
        self.assertEqual(review.quick('这个机器人非常厉害','Этот робот невероятно крутой, просто посмотрите, что он умеет'),'')

    def test_real_request_and_plain_words_for_troubles(self):
        seen=[];codes=[500,200]
        class Server(BaseHTTPRequestHandler):
            def do_POST(self):
                seen.append((self.headers['Authorization'],json.loads(self.rfile.read(int(self.headers['Content-Length'])))));code=codes.pop(0)
                self.send_response(code);self.end_headers();self.wfile.write(b'\n\n'+json.dumps(dict(choices=[dict(message=dict(content='{"lines":[]}'))],usage=dict(total_tokens=7))).encode())
            def log_message(self,*_):pass
        server=HTTPServer(('127.0.0.1',0),Server);threading.Thread(target=server.serve_forever,daemon=True).start();self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        with patch.object(review,'URL',f'http://127.0.0.1:{server.server_port}/chat/completions'),patch.dict(os.environ,{'NO_PROXY':'127.0.0.1'}):
            self.assertEqual(review.ask([{'role':'user','content':'x'}],'sk-secret',wait=lambda _:None),('{"lines":[]}',7))
            self.assertEqual(seen[1][0],'Bearer sk-secret');self.assertEqual(seen[1][1]['response_format'],{'type':'json_object'});self.assertNotIn('sk-secret',json.dumps(seen[1][1]))
        for code,word in ((401,'ключ'),(402,'деньги'),(400,'400')):
            calls=[]
            with self.assertRaisesRegex(review.ReviewError,word):review.ask([],'k',send=lambda *a,**k:calls.append(1) or SimpleNamespace(status_code=code,text=''),wait=lambda _:None)
            self.assertEqual(len(calls),1)

    def test_key_is_kept_only_in_the_credential_store(self):
        kept={};store=SimpleNamespace(load_secret=lambda i:kept.get(i,''),save_secret=kept.__setitem__,delete_secret=lambda i:kept.pop(i,None))
        with patch.object(review,'_store',lambda:store),patch.dict(os.environ,{},clear=False):
            os.environ.pop('DEEPSEEK_API_KEY',None)
            self.assertEqual(review.load_key(),'');review.save_key('  sk-0123456789abcdef  ');self.assertEqual(review.load_key(),'sk-0123456789abcdef')
            with self.assertRaises(review.ReviewError):review.save_key('мой ключ')
            review.save_key('');self.assertEqual((review.load_key(),kept),('',{}))
        self.assertFalse(any('sk-' in f.read_text(encoding='utf-8') for f in Path(self.tmp.name).glob('*.json')))

    def test_nothing_is_sent_without_consent_or_key(self):
        from plugins.scene_studio import plugin as ui
        studio=ui.SceneStudioPlugin()
        with patch.object(studio,'_open',lambda _:(self.m.folder,self.m)),patch.object(ui,'run_worker') as run:
            for key,consent,word in (('sk-x',False,'Разрешите'),('',True,'ключ')):
                with patch.object(review,'load_key',lambda key=key:key),self.assertRaisesRegex(Exception,word):list(studio.run_review('v.mp4','',consent))
            run.assert_not_called()


if __name__=='__main__':unittest.main()
