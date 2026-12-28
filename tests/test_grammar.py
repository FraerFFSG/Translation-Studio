"""The name of a voice decides how it speaks about itself."""
import json
import sys
import unittest
from pathlib import Path
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from plugins.scene_studio.studio import editor,pipeline as p
from plugins.scene_studio.studio.grammar import kind_of_name,regender


class GrammarTests(unittest.TestCase):
    def test_name_tells_who_it_is(self):
        self.assertEqual([kind_of_name(n) for n in ('Мужчина 2','Женщина','Мама','Папа Карло','Ребёнок','Генри','')],['м','ж','ж','м','','',''])

    def test_first_person_words_change_both_ways(self):
        pairs=[('который я видела до сих пор','который я видел до сих пор'),('Я смогла, я пришла и я осталась','Я смог, я пришёл и я остался'),
               ('Я рада и готова','Я рад и готов'),('я провела день','я провёл день')]
        for woman,man in pairs:
            self.assertEqual(regender(woman,'м'),man);self.assertEqual(regender(man,'ж'),woman)

    def test_other_words_stay(self):
        for text in ('Мама сказала, что я прав','Она купила мотоцикл','Я не вижу стола и угла','Проблема была решена, я знаю'):
            self.assertEqual(regender(text,'м'),text)
        self.assertEqual(regender('Я смотрю футбол и финал','ж'),'Я смотрю футбол и финал')
        self.assertEqual(regender('Я была',''),'Я была')

    def test_renamed_voice_corrects_only_its_lines(self):
        with tempfile.TemporaryDirectory() as folder:
            m=p.Manifest(Path(folder))
            m.data.update(voices={'A':{'name':'Женщина 1','kind':'ж','sample':''},'B':{'name':'Женщина 2','kind':'ж','sample':''}},
                          scenes=[dict(id=1,start=0,end=4,segments=[dict(start=0,end=1,text='I came',speaker='A'),dict(start=2,end=3,text='I came',speaker='B')],ru=['Я пришла','Я пришла'],dub_audio='x')])
            send=lambda name,n:editor.apply(m,json.dumps(dict(n=n,stamp=editor.stamp(m),actions=[dict(seq=n,type='name',voice='A',name=name)])))
            answer,words=send('Мужчина',1)
            self.assertEqual(m.data['scenes'][0]['ru'],['Я пришёл','Я пришла']);self.assertTrue(answer['redraw']);self.assertIn('1',words)
            self.assertNotIn('dub_audio',m.data['scenes'][0]);self.assertEqual(p.line_genders(m,m.data['scenes'][0],{}),['м','ж'])
            answer,_=send('Мужчина Генри',2);self.assertNotIn('redraw',answer)


if __name__=='__main__':unittest.main()
