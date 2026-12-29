"""Interruptible process boundary for auxiliary models, separate from Gradio."""
import collections
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from .ffmpeg_tools import WGP_ROOT,NO_WINDOW
from .diagnostics import record


def reason(tail,code):
    """The last exception of a worker in plain words; its whole output stays in the plugin's journal."""
    text=''
    for line in tail:
        if m:=re.match(r'(?:[\w.]+\.)?(\w*(?:Error|Exception|Interrupt|Exit)):?\s*(.*)',line):text=m[2] or m[1]
    if re.search('out of memory',text,re.IGNORECASE):return 'Не хватило видеопамяти. Закройте другие программы, занимающие видеокарту, и повторите шаг: готовое сохранено.'
    return text or f'Модель неожиданно завершилась (код {code}). Повторите шаг: готовое сохранено.'


def command(script,*args):
    return [sys.executable,'-u',str(Path(__file__).with_name('worker_main.py')),script,*map(str,args)]


def run(script,folder,log,extra=(),timeout=600):
    from . import pipeline as p
    p.check_cancelled()
    process=subprocess.Popen(command(script,folder,*extra),
                             cwd=WGP_ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                             text=True,encoding='utf-8',errors='replace',creationflags=NO_WINDOW,
                             env={**os.environ,'HF_HUB_DISABLE_XET':'1','PYTHONIOENCODING':'utf-8:replace'})
    lines=collections.deque()
    tail=collections.deque(maxlen=24)
    def read():
        for line in process.stdout:
            if line.strip() and not re.search(r'it/s\]|s/it\]|\d+%\|',line):tail.append(line.strip())  # not the bars of a model
            if line.startswith('SCENE_PROGRESS:'):lines.append(line[len('SCENE_PROGRESS:'):].strip())
    reader=threading.Thread(target=read,daemon=True)
    reader.start()
    last=time.monotonic()
    try:
        while process.poll() is None:
            p.check_cancelled()
            while lines:
                log(lines.popleft())
                last=time.monotonic()
            if time.monotonic()-last>timeout:raise RuntimeError('Модель не отвечает: задача остановлена, готовые файлы сохранены.')
            time.sleep(.2)
        reader.join(timeout=2)
        while lines:log(lines.popleft())
        p.check_cancelled()
        if process.returncode:
            record(script,'error',output=list(tail),returncode=process.returncode)
            raise RuntimeError(reason(tail,process.returncode))
    finally:
        if process.poll() is None:
            process.terminate()
            try:process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        reader.join(timeout=2)
        process.stdout.close()


def log(message):
    print('SCENE_PROGRESS:'+str(message).replace('\n',' '),flush=True)
