"""Small translation/ASR engines isolated from WanGP's generation models."""
import gc
import os
from pathlib import Path
from .ffmpeg_tools import WGP_ROOT

CKPTS=WGP_ROOT/'ckpts'
_dll_handles=[]


def cuda_libraries():
    # CT2 uses CUDA 12, while this portable Torch distribution uses CUDA 13.
    # Keep both runtimes installed; resolve CT2's libraries explicitly.
    if os.name!='nt':return
    runtime=CKPTS/'scene_studio_runtime/cuda12'
    candidates=[Path(os.environ.get('CUDA_PATH','C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8'))/'bin']
    candidates.extend(root/'bin' for root in Path('C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA').glob('v12*'))
    toolkit=next((root for root in candidates if (root/'cublas64_12.dll').is_file()),None)
    if toolkit is not None:
        import shutil
        runtime.mkdir(parents=True,exist_ok=True)
        for name in ('cublas64_12.dll','cublasLt64_12.dll','cudart64_12.dll'):
            if not (runtime/name).is_file():shutil.copy2(toolkit/name,runtime/name)
        if (toolkit.parent/'LICENSE').is_file() and not (runtime/'LICENSE.CUDA12.txt').is_file():
            shutil.copy2(toolkit.parent/'LICENSE',runtime/'LICENSE.CUDA12.txt')
    roots=[runtime] if all((runtime/name).is_file() for name in ('cublas64_12.dll','cublasLt64_12.dll','cudart64_12.dll')) else [runtime,*candidates]
    import torch
    packages=Path(torch.__file__).parents[1]
    roots+=[packages/'torch/lib',packages/'nvidia/cublas/bin',packages/'nvidia/cuda_runtime/bin']
    if not any((root/'cublas64_12.dll').is_file() for root in roots):
        raise RuntimeError('Для распознавания речи нужны библиотеки CUDA 12: установите NVIDIA CUDA Toolkit 12 или пакеты nvidia-cublas-cu12 и nvidia-cuda-runtime-cu12.')
    for root in roots:
        if root.is_dir():
            _dll_handles.append(os.add_dll_directory(str(root)))
            os.environ['PATH']=str(root)+os.pathsep+os.environ.get('PATH','')


def snapshot(repo,folder,patterns,log=print):
    from huggingface_hub import HfApi,hf_hub_download
    import fnmatch,hashlib,time,requests
    from concurrent.futures import ThreadPoolExecutor
    log(f'Проверяю веса {repo}…')
    folder=Path(folder)
    info=HfApi().model_info(repo,files_metadata=True)
    def fetch(item):
        target=folder/item.rfilename
        if target.is_file() and target.stat().st_size==item.size:return
        if (item.size or 0)<50*1024**2:
            hf_hub_download(repo,item.rfilename,revision=info.sha,local_dir=str(folder))
            return
        target.parent.mkdir(parents=True,exist_ok=True)
        temp=target.with_suffix(target.suffix+'.part')
        prefix=temp.stat().st_size if temp.exists() else 0
        ranges=[(start,min(item.size,start+32*1024**2)) for start in range(prefix,item.size,32*1024**2)]
        def fetch_range(bounds):
            start,end=bounds
            part=temp.with_name(temp.name+f'-{start}')
            if part.exists() and part.stat().st_size==end-start:return part
            for attempt in range(3):
                try:
                    with requests.get(f'https://huggingface.co/{repo}/resolve/main/{item.rfilename}',
                                      params={'download':'true','cb':str(time.time())},headers={'Range':f'bytes={start}-{end-1}'},
                                      stream=True,timeout=(20,60)) as response:
                        response.raise_for_status()
                        if response.status_code!=206:raise RuntimeError('Сервер не поддерживает частичную загрузку.')
                        with part.open('wb') as stream:
                            for block in response.iter_content(1024**2):stream.write(block)
                    if part.stat().st_size!=end-start:raise RuntimeError('Неполный блок весов.')
                    log(f'Загрузка {item.rfilename}: блок {start//(32*1024**2)+1}, {end/1024**2:.0f} МБ.')
                    return part
                except Exception:
                    if attempt==2:raise
        with ThreadPoolExecutor(16) as downloads:parts=list(downloads.map(fetch_range,ranges))
        import shutil
        with temp.open('ab') as stream:
            for part in parts:
                with part.open('rb') as source:shutil.copyfileobj(source,stream,4*1024**2)
        if temp.stat().st_size!=item.size:raise RuntimeError(f'Неполная загрузка {item.rfilename}.')
        expected=getattr(item.lfs,'sha256',None) if item.lfs else None
        digest=hashlib.sha256()
        with temp.open('rb') as stream:
            for block in iter(lambda:stream.read(4*1024**2),b''):digest.update(block)
        if expected and digest.hexdigest()!=expected:
            temp.unlink(missing_ok=True)
            raise RuntimeError(f'Повреждены веса {item.rfilename}.')
        os.replace(temp,target)
        for part in parts:part.unlink(missing_ok=True)
        log(f'Веса загружены: {item.rfilename}.')
    with ThreadPoolExecutor(3) as pool:list(pool.map(fetch,[s for s in info.siblings if any(fnmatch.fnmatch(s.rfilename,p) for p in patterns)]))
    return str(folder)


def ensure_nllb(log=print):
    target=CKPTS/'nllb-600m-ct2-int8'
    if (target/'model.bin').is_file():return target
    source=CKPTS/'nllb-200-distilled-600M'
    snapshot('facebook/nllb-200-distilled-600M',source,
             ['config.json','generation_config.json','pytorch_model.bin','tokenizer*','sentencepiece*','special_tokens_map.json'],log)
    from ctranslate2.converters import TransformersConverter
    log('Конвертирую NLLB в INT8 — один раз при установке…')
    class PortableConverter(TransformersConverter):
        def load_model(self,model_class,model_name_or_path,**kwargs):
            # WanGP pins Transformers 4.54; newer CT2 converters use its newer
            # dtype spelling. Keep compatibility local to this converter.
            if 'dtype' in kwargs:kwargs['torch_dtype']=kwargs.pop('dtype')
            return model_class.from_pretrained(model_name_or_path,**kwargs)
    PortableConverter(str(source),copy_files=['tokenizer.json','tokenizer_config.json','sentencepiece.bpe.model','special_tokens_map.json']).convert(str(target),quantization='int8_float16',force=True)
    return target


def split_sentences(text):
    """NLLB is a sentence model: given two sentences it often translates only one of them."""
    import re
    parts=[p for p in re.split(r'(?<=[.!?…])\s+|(?<=[。！？])',text.strip()) if p.strip()]
    result=[]
    for part in parts:
        # "Mr. Smith" and "J. Doe" are not sentence ends.
        if result and re.search(r'\b(?:Mr|Mrs|Ms|Dr|St|vs|[A-Z])\.$',result[-1]):result[-1]+=' '+part
        else:result.append(part)
    return result or [text]


def tidy_sentence(source,value):
    """Remove dialogue dashes and doubled sentences that the model invents for very short lines."""
    import re
    value=value.strip()
    if not source.lstrip().startswith(('-','–','—')) and re.match(r'[-–—]\s',value):
        parts=[p.strip() for p in re.split(r'(?:^|\s)[-–—]\s+',value) if p.strip()]
        unique=[p for i,p in enumerate(parts) if p not in parts[:i]]
        value=' '.join(unique)
    value=re.sub(r'\s+(?=[.,!?…])','',value)
    # "What's up?" -> "Что случилось? Что случилось?", "No." -> "Нет, нет, нет."
    said=re.findall(r"[\w']+",source.lower())
    if len(said)==len(set(said)):
        value=re.sub(r'\b(\w+)(?:,\s*\1\b)+',r'\1',value,flags=re.IGNORECASE)
        value=re.sub(r'([^.!?]+[.!?])(?:\s*\1)+',r'\1',value)
    return value


class NLLBTranslator:
    def __init__(self,language='en',log=print):
        cuda_libraries()
        import ctranslate2
        from transformers import AutoTokenizer
        folder=ensure_nllb(log)
        self.tokenizer=AutoTokenizer.from_pretrained(str(CKPTS/'nllb-200-distilled-600M'),local_files_only=True,src_lang='eng_Latn')
        self.model=ctranslate2.Translator(str(folder),device='cuda',compute_type='int8_float16')
        self.language=language

    def set_context(self,language,**kwargs):self.language=language

    def translate_lines(self,lines):
        from .models import validate_russian_lines
        codes={'en':'eng_Latn','ru':'rus_Cyrl','de':'deu_Latn','fr':'fra_Latn','es':'spa_Latn','it':'ita_Latn','uk':'ukr_Cyrl','ja':'jpn_Jpan','zh':'zho_Hans','ko':'kor_Hang','pt':'por_Latn'}
        if self.language not in codes:raise ValueError(f'NLLB: язык {self.language} пока не настроен. Выберите Qwen3.')
        if self.language=='ru':return list(lines)
        self.tokenizer.src_lang=codes[self.language]
        pieces=[split_sentences(text) for text in lines]
        flat=[piece for group in pieces for piece in group]
        tokens=[self.tokenizer.convert_ids_to_tokens(self.tokenizer.encode(text)) for text in flat]
        outputs=self.model.translate_batch(tokens,target_prefix=[['rus_Cyrl'] for _ in flat],beam_size=4,max_decoding_length=512)
        translated=[]
        for result in outputs:
            ids=self.tokenizer.convert_tokens_to_ids(result.hypotheses[0])
            translated.append(self.tokenizer.decode(ids,skip_special_tokens=True).strip())
        ready=iter(map(tidy_sentence,flat,translated))
        results=[' '.join(next(ready) for _ in group) for group in pieces]
        validated=validate_russian_lines(lines,results)
        # The source FP32 checkpoint is a conversion cache. The working INT8
        # model and its tokenizer stay installed for the next launch.
        original=CKPTS/'nllb-200-distilled-600M/pytorch_model.bin'
        if (CKPTS/'nllb-600m-ct2-int8/model.bin').is_file() and original.is_file():
            try:
                size=original.stat().st_size
                original.unlink()
                from .diagnostics import record
                record('conversion_cache','cleaned',bytes=size)
            except OSError:pass
        return validated

    def unload(self):
        self.model.unload_model()
        del self.model
        gc.collect()


class TextTranslator:
    """Existing Qwen3 4B, no vision tower and no reasoning-token overhead."""
    def __init__(self):
        import torch
        from transformers import AutoTokenizer,Qwen3ForCausalLM
        from mmgp import offload
        folder=CKPTS/'Qwen3'
        self.tokenizer=AutoTokenizer.from_pretrained(str(folder),local_files_only=True)
        self.model=offload.fast_load_transformers_model(str(folder/'qwen3_quanto_bf16_int8.safetensors'),modelClass=Qwen3ForCausalLM,
                          defaultConfigPath=str(folder/'config.json'),default_dtype=torch.bfloat16,ignore_unused_weights=True)
        self.model.eval().requires_grad_(False)
        self.model.forward=torch.compiler.disable(self.model.forward)
        self.offloader=offload.profile({'model':self.model},profile_no=offload.profile_type.LowRAM_LowVRAM,
                          budgets={'model':max(1200,min(7000,torch.cuda.mem_get_info()[0]//2**20-1800))},compile=False,verboseLevel=0)
        self.model.forward=torch.compiler.disable(self.model.forward)
        self.context=''

    def set_context(self,language=None,before='',after='',**kwargs):
        self.context=f'Context only (do not translate it):\nPrevious: {before}\nFollowing: {after}\n'

    def translate_lines(self,lines):
        import torch
        from .models import parse_translation_response
        numbered='\n'.join(f'{i+1}| {text}' for i,text in enumerate(lines))
        prompt=('Переведи каждую пронумерованную реплику на естественный русский язык. '
                'Переводи также отдельные слова и разговорные выражения. Сохраняй смысл, числа, стиль речи и границы реплик. '
                'Обычные английские слова обязательно заменяй русскими. Латиницей можно оставить только имена, бренды и технические сокращения. '
                'Формат каждой строки: N| русский перевод. Только перевод, без пояснений. '
                'Каждый номер переводит только исходную строку с тем же номером.\n'+self.context+'\nРеплики:\n'+numbered)
        text=self.tokenizer.apply_chat_template([{'role':'system','content':'Ты профессиональный переводчик субтитров на русский язык.'},
                         {'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inputs=self.tokenizer(text,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            output=self.model.generate(**inputs,max_new_tokens=min(1400,max(256,int(sum(map(len,lines))*1.5)+128)),do_sample=False,max_time=90)
        eos=self.model.generation_config.eos_token_id
        complete=int(output[0,-1]) in ([eos] if isinstance(eos,int) else eos)
        raw=self.tokenizer.decode(output[0,inputs['input_ids'].shape[1]:],skip_special_tokens=True)
        return parse_translation_response(lines,raw,complete)

    def unload(self):
        import torch
        self.offloader.release()
        del self.model,self.offloader
        gc.collect()
        torch.cuda.empty_cache()


def fast_vram(log=print):
    """WanGP's own start-up step. Nothing may touch the GPU before it, not even an import of the model loader."""
    try:
        from shared.cuda_memory import apply_startup_settings
        apply_startup_settings(['scene_studio'],str(WGP_ROOT/'wgp_config.json'))
    except Exception as exc:  # only the speed depends on it
        log(f'Ускоренная видеопамять недоступна: {exc}')


def feminine(text):
    """«Рад, что ты здесь» -> «Рада, что ты здесь», «я не упомянул» -> «я не упомянула»: the model forgets the speaker in short lines."""
    import re
    short=r'(рад|должен|готов|уверен|согласен|счастлив|занят|один)'
    forms={'должен':'должна','уверен':'уверена','согласен':'согласна','один':'одна'}
    said=lambda m:m[1]+(m[2][0]+(forms.get(m[2].lower()) or m[2].lower()+'а')[1:])
    text=re.sub(r'(?i)((?:^|[.!?…]\s+))(рад)\b(?=[,.! ])',said,text)
    filler=r'(?:ещё|еще|не|уже|так|тоже|бы|просто|только|никогда|очень|всегда|сама?|это|её|его|их|тебя|вас|тебе|вам|-|,|\s)*'
    text=re.sub(r'(?i)(\bя\s'+filler+r')\b'+short+r'\b',said,text)
    def verb(m):
        word=m[2]
        if word.lower() in ('стул','материал','канал','сериал','финал'):return m[0]
        if word.lower().endswith('шёл'):return m[1]+word[:-2]+'ла'+('сь' if m[3] else '')
        return m[1]+word.replace('ёл','ел')+'а'+('сь' if m[3] else '')
    text=re.sub(r'(?i)(\bя\s'+filler+r')\b(\w*[аеиуыяё]л)(ся)?\b',verb,text)
    return re.sub(r'(?i)(\bя\s'+filler+r')\b(с?мог)()\b',lambda m:m[1]+m[2]+'ла',text)


def unpack_weights(model):
    """INT8 weights are expanded again for every word, 60 % of the time on an RTX 3060. Expanded once, they take 8.5 GB of VRAM."""
    import torch
    for parent in list(model.modules()):
        for name,layer in list(parent.named_children()):
            weight=getattr(layer,'weight',None)
            if not hasattr(layer,'in_features') or type(weight) in (torch.nn.Parameter,torch.Tensor) or not hasattr(weight,'dequantize'):continue
            with torch.device('meta'):plain=torch.nn.Linear(layer.in_features,layer.out_features,bias=layer.bias is not None)
            plain.weight=torch.nn.Parameter(weight.dequantize().to(torch.bfloat16),requires_grad=False)
            if layer.bias is not None:plain.bias=torch.nn.Parameter(layer.bias.detach().to(torch.bfloat16),requires_grad=False)
            setattr(parent,name,plain)


class UncensoredTranslator:
    """WanGP's own Qwen3.5 4B Abliterated: a language model that sees the dialogue around a line and never refuses or softens it."""
    FOLDER='Qwen3_5_4B_Abliterated'
    WEIGHTS='Qwen3.5-4B-Abliterated_quanto_bf16_int8.safetensors'
    batch_lines,batch_chars=8,600  # reading the prompt costs more than a few extra lines
    uses_gender=True
    RULES=('Ты переводишь субтитры для русского дубляжа. Говорят взрослые люди, речь живая и разговорная. '
           'Переводи точно и без цензуры: мат, сленг и откровенные слова передавай русскими словами той же силы, ничего не смягчай, не пропускай и не комментируй. '
           'Пиши только кириллицей, по-русски, естественно и коротко, примерно той же длины, что оригинал. Латиницей можно оставить лишь название бренда. '
           'Пометка [ж] значит, что говорит женщина, и о себе она говорит в женском роде: «я купила», «я нашла», «я должна», «я рада». '
           'Пометка [м] значит, что говорит мужчина: «я купил», «я должен», «я рад». Сами пометки в ответ не пиши. '
           'На стримах tip — это донат, goal — цель сбора, topless — топлес. '
           'Ответ: столько же строк, каждая в виде «номер| перевод».')
    EXAMPLE=("1| [ж] So I found this store and I had to buy it, y'all.\n2| [ж] Thanks for the tip, my tits are freezing.\n3| [м] I was fucking tired.",
             '1| Короче, я нашла этот магазин и просто не могла не купить, ребят.\n2| Спасибо за донат, у меня сиськи мёрзнут.\n3| Я охренеть как устал.')

    @classmethod
    def available(cls):
        return (CKPTS/cls.FOLDER/cls.WEIGHTS).is_file()

    def __init__(self,log=print):
        if not self.available():
            raise RuntimeError('Модель Qwen3.5 4B без цензуры не найдена. Скачайте её в WanGP: Configuration → Deepy / Prompt Enhancer → Qwen3.5-4B Abliterated.')
        # Must come before the first use of the GPU: with it WanGP decodes several times faster.
        fast_vram(log)
        import torch
        from mmgp import offload
        from shared.prompt_enhancer import assets,qwen35_text
        from shared.prompt_enhancer.qwen35_vl import alias_qwen35_text_embedding_for_mmgp,enhancer_quantization_QUANTO_INT8
        self.runtime=qwen35_text
        self.model=qwen35_text.load_qwen35_text_prompt_enhancer(assets_dir=str(CKPTS/self.FOLDER),default_dtype=torch.bfloat16,
                          backend=enhancer_quantization_QUANTO_INT8,variant=assets.QWEN35_VARIANT_4B,speculative_decoding=False)
        self.model.eval()
        if torch.cuda.mem_get_info()[0]>9.8*2**30:unpack_weights(self.model)
        # The same settings as WanGP's prompt enhancer: replayed CUDA graphs and the weights that fit kept in VRAM.
        self.model._mm_pinned_pool=True
        self.offloader=offload.profile({'llm_model':self.model,'embedding_model':alias_qwen35_text_embedding_for_mmgp(self.model)},
                          profile_no=offload.profile_type.AutoRAM_AutoVRAM,quantizeTransformer=False,pinnedMemory=False,smartPinning=0,
                          autoPreload=True,cudaGraphs=['llm_model'] if self.model._lm_engine_mmgp_graphs else False,cpuCompute=['llm_model'],
                          budgets={'llm_model':10000,'embedding_model':2000},verboseLevel=0)
        self.context,self.genders,self.remark,self.language='',None,'',None

    def set_context(self,language=None,before='',after='',genders=None,remark='',**kwargs):
        self.context=f'Для понимания, не переводить. До этого: {before or "—"}\nПосле: {after or "—"}\n\n'
        self.genders,self.remark,self.language=genders,remark,language

    def translate_lines(self,lines):
        from .models import parse_translation_response
        if self.language=='ru':return list(lines)
        genders=self.genders if self.genders and len(self.genders)==len(lines) else ['']*len(lines)
        numbered='\n'.join(f'{i+1}| '+(f'[{g}] ' if g else '')+text for i,(text,g) in enumerate(zip(lines,genders)))
        messages=[{'role':'system','content':self.RULES},{'role':'user','content':self.EXAMPLE[0]},{'role':'assistant','content':self.EXAMPLE[1]},
                  {'role':'user','content':self.context+(self.remark+'\n\n' if self.remark else '')+'Переведи:\n'+numbered}]
        raw=self.runtime._generate_messages(self.model,[messages],min(1400,max(160,int(sum(map(len,lines))*1.2)+80)),
                                            do_sample=bool(self.remark),temperature=.5,top_p=.9,seed=7,thinking_enabled=False)[0]
        import re
        raw=re.sub(r'(?m)^(\s*\d+\s*\|\s*)\[[жм]\]\s*',r'\1',raw)
        spoken=[]
        for line in raw.splitlines():
            number=re.match(r'\s*(\d+)\s*\|\s*',line)
            female=number and int(number[1])<=len(genders) and genders[int(number[1])-1]=='ж'
            spoken.append(number[0]+feminine(line[number.end():]) if female else line)
        return parse_translation_response(lines,'\n'.join(spoken),bool(raw.strip()))

    def unload(self):
        import torch
        self.runtime._unload_prompt_enhancer_text_runtime(self.model)
        self.offloader.release()
        del self.model,self.offloader
        gc.collect()
        torch.cuda.empty_cache()


def voice_gender(path):
    """«ж» or «м» from the pitch of a voice sample; an empty string when it is not certain."""
    import numpy as np
    import soundfile as sf
    try:audio,rate=sf.read(str(path),dtype='float32')
    except (OSError,RuntimeError):return ''
    if audio.ndim>1:audio=audio.mean(axis=1)
    size=int(rate*.04)
    found=[]
    for at in range(0,min(len(audio),30*rate)-size,size):
        frame=audio[at:at+size]
        if np.sqrt(np.mean(frame**2))<.02:continue
        frame=frame-frame.mean()
        same=np.correlate(frame,frame,'full')[size-1:]
        low,high=int(rate/400),int(rate/70)
        best=low+int(same[low:high].argmax())
        if same[best]>.45*same[0]:found.append(rate/best)
    if len(found)<15:return ''
    pitch=float(np.median(found))
    return 'ж' if pitch>175 else 'м' if pitch<145 else ''


def word_segments(segment,words,size):
    """Restore usable subtitle slots after batched VAD concatenates speech."""
    groups=[]
    current=[]
    for word in words:
        if current and (word['start']-current[-1]['end']>.65 or word['end']-current[0]['start']>8 or
                        (current[-1]['word'].rstrip().endswith(('.','?','!')) and current[-1]['end']-current[0]['start']>1)):
            groups.append(current);current=[]
        current.append(word)
    if current:groups.append(current)
    return [dict(start=group[0]['start'],end=max(group[0]['start']+.05,group[-1]['end']),
                 text=''.join(w['word'] for w in group).strip(),words=group,
                 avg_logprob=segment.avg_logprob,
                 needs_review=segment.avg_logprob<-.65 or any(w['probability']<.4 for w in group),
                 asr_model='faster-whisper '+size) for group in groups]


class FasterTranscriber:
    def __init__(self,size='medium',log=print):
        cuda_libraries()
        from faster_whisper import WhisperModel,BatchedInferencePipeline
        self.log=log
        self.size=size
        folder=CKPTS/'faster-whisper'/size
        if not (folder/'model.bin').is_file():
            snapshot('Systran/faster-whisper-'+size,folder,['model.bin','config.json','tokenizer.json','vocabulary.*','preprocessor_config.json'],log)
        self.model=WhisperModel(str(folder),device='cuda',compute_type='int8_float16',cpu_threads=8,num_workers=1)
        self.pipeline=BatchedInferencePipeline(self.model)

    def transcribe(self,audio,language=None):
        self.log('Распознаю речь пакетами; сохраняю метки слов и сомнительные места…')
        segments,info=self.pipeline.transcribe(str(audio) if isinstance(audio,(str,Path)) else audio,batch_size=4,beam_size=5,word_timestamps=True,vad_filter=True,language=language)
        result=[]
        for segment in segments:
            words=[dict(start=round(w.start,3),end=round(w.end,3),word=w.word,probability=round(w.probability,3)) for w in (segment.words or [])]
            if words:result.extend(word_segments(segment,words,self.size))
            else:result.append(dict(start=round(segment.start,3),end=round(segment.end,3),text=segment.text.strip(),words=[],
                                    avg_logprob=segment.avg_logprob,needs_review=True,asr_model='faster-whisper '+self.size))
            self.log(f'Речь: {segment.end:.1f}/{info.duration:.1f} с; реплик {len(result)}.')
        return info.language,result

    def unload(self):
        self.model.model.unload_model()
        del self.pipeline,self.model
        gc.collect()
