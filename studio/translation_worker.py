"""Cancellable translation process with durable per-batch checkpoints."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))

from plugins.scene_studio.studio import pipeline as p
from plugins.scene_studio.studio.models import VisionLanguage,FastTranslator
from plugins.scene_studio.studio.worker_runner import log


NAMES={'uncensored':'Qwen3.5 без цензуры','nllb':'NLLB','qwen3':'Qwen3','qwen':'Qwen VL','gemma':'Gemma'}


def load(kind,language):
    from plugins.scene_studio.studio import acceleration as a
    if kind=='uncensored':return a.UncensoredTranslator(log)
    if kind=='nllb':return a.NLLBTranslator(language,log)
    if kind=='qwen3':return a.TextTranslator()
    return FastTranslator() if kind=='gemma' else VisionLanguage()


def second(kind):
    """The model that takes over where the chosen one fails."""
    from plugins.scene_studio.studio.acceleration import UncensoredTranslator
    if kind=='uncensored':return 'nllb'
    return 'uncensored' if UncensoredTranslator.available() else 'qwen3' if kind=='nllb' else 'nllb'


def translate(folder,kind,ids,redo):
    m=p.Manifest(folder)
    model=None
    try:
        model=load(kind,m.data.get('language','en'))
        fresh=redo=='all' or not any(any(s.get('ru') or []) for s in m.data['scenes'])
        p.stage_translate(m,model,ids,log,redo)
        if fresh:
            m.data['translator']=kind
            m.save()
    finally:
        if model is not None:model.unload()
    return p.translation_leftovers(m,ids)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('folder')
    parser.add_argument('--model',choices=list(NAMES),default='uncensored')
    parser.add_argument('--redo',choices=['','weak','all'],default='')
    parser.add_argument('--scenes',required=True)
    args=parser.parse_args()
    m=p.Manifest(args.folder)
    ids=[int(i) for i in args.scenes.split(',')]
    selected=[s for s in m.data['scenes'] if s['id'] in ids and s.get('segments')]
    if not selected:raise RuntimeError('Нет выбранных сцен с распознанной речью.')
    if not args.redo and all(s.get('ru_done') for s in selected):
        p.stage_translate(m,None,ids,log)
        return
    log('Загружаю переводчик; '+('старый перевод останется, пока не готов новый…' if args.redo=='all' else 'сохранённые реплики переводиться повторно не будут…'))
    other=second(args.model)
    try:
        left=translate(args.folder,args.model,ids,args.redo)
    except p.TaskCancelled:raise
    except Exception as exc:
        import traceback
        traceback.print_exc()
        log(f'{NAMES[args.model]} не завершил перевод ({exc}); продолжаю только незавершённые строки через {NAMES[other]}.')
        translate(args.folder,other,ids,'')
        return
    if left:
        log(f'Загружаю {NAMES[other]}: осталось трудных реплик {left}.')
        try:left=translate(args.folder,other,ids,'weak')
        except p.TaskCancelled:raise
        except Exception as exc:  # the film can be finished without it
            log(f'Второй переводчик недоступен: {exc}')
    if left:log(f'Отмечено для проверки реплик: {left}.')


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8',errors='replace')
    try:main()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
