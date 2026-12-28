import gc
import json
import re
from pathlib import Path

import torch

from .ffmpeg_tools import WGP_ROOT
from .diagnostics import record

CKPTS = WGP_ROOT / "ckpts"
QWEN_DIR = CKPTS / "Qwen2.5-VL-7B-Instruct"
QWEN_FILE = QWEN_DIR / "Qwen2.5-VL-7B-Instruct_quanto_bf16_int8.safetensors"
WHISPER_DIR = CKPTS / "whisper"
FAST_TRANSLATOR_DIR = CKPTS / "gemma-2-2b-it"
FAST_TRANSLATOR_FILE = FAST_TRANSLATOR_DIR / "gemma-2-2b-it_quanto_bf16_int8.safetensors"


class TranslationResponseError(RuntimeError):
    """Validated complete lines survive a malformed or interrupted batch."""
    def __init__(self,message,partial,rejected=()):
        super().__init__(message)
        self.partial=partial
        self.rejected=list(rejected)  # what the model said where partial is empty


def parse_translation_response(source,raw,complete=True):
    result={}
    for line in raw.splitlines():
        match=re.match(r'\s*(\d+)\s*\|\s*(.*)',line)
        if match:
            value,number=match[2].strip(),int(match[1])-1
            if number<len(source) and not re.match(r'\s*[-–—]',source[number]):value=re.sub(r'^[-–—]\s+','',value)
            result[number]=value
    # A time/token limit can stop in the middle of a perfectly Cyrillic word.
    # Only earlier numbered lines are safe; never accept the unfinished tail.
    if not complete and result:result.pop(max(result))
    values=[result.get(i,'') for i in range(len(source))]
    partial=[]
    for original,value in zip(source,values):
        try:validate_russian_lines([original],[value])
        except TranslationResponseError:partial.append('')
        else:partial.append(value)
    if not all(partial):
        reason='ответ оборвался до завершения' if not complete else 'ответ содержит пропущенные или некорректные строки'
        record('translation_model','incomplete_response',reason=reason,response=raw,completed=sum(bool(v) for v in partial),total=len(source))
        raise TranslationResponseError(reason,partial,values)
    return partial


class Transcriber:
    def __init__(self, size="medium"):
        import whisper
        WHISPER_DIR.mkdir(parents=True, exist_ok=True)
        self.model = whisper.load_model(size, device="cuda", download_root=str(WHISPER_DIR))
        self.whisper = whisper

    def transcribe(self, audio):
        result = self.whisper.transcribe(self.model, audio, fp16=True, task="transcribe", verbose=None)
        return result.get("language", "unknown"), [
            {"start": round(s["start"], 2), "end": round(s["end"], 2), "text": s["text"].strip()}
            for s in result.get("segments", []) if s["text"].strip()
        ]

    def unload(self):
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


class VisionLanguage:
    def __init__(self):
        from mmgp import offload
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(
            str(QWEN_DIR), local_files_only=True, min_pixels=128 * 28 * 28,
            max_pixels=256 * 28 * 28,
        )
        model = offload.fast_load_transformers_model(
            str(QWEN_FILE),
            modelClass=Qwen2_5_VLForConditionalGeneration,
            defaultConfigPath=str(QWEN_DIR / "config.json"),
            default_dtype=torch.bfloat16,
            ignore_unused_weights=True,
        )
        model.eval().requires_grad_(False)
        # MMGP's memory bookkeeping uses a Python iterator; don't let a global
        # WanGP compile profile trace it through the text model's forward pass.
        model.forward = torch.compiler.disable(model.forward)
        self.model = model
        free_mib = torch.cuda.mem_get_info()[0] // 2**20
        self.offloader = offload.profile(
            {"model": model}, profile_no=offload.profile_type.LowRAM_LowVRAM,
            budgets={"model": max(900, min(6500, free_mib - 2400))},
            verboseLevel=0, compile=False,
        )
        model.forward = torch.compiler.disable(model.forward)

    def ask(self, prompt, image=None, max_new_tokens=300):
        content = ([{"type": "image"}] if image is not None else []) + [{"type": "text", "text": prompt}]
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image] if image is not None else None, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, max_time=90)
        eos=self.model.generation_config.eos_token_id
        eos=[eos] if isinstance(eos,int) else (eos or [])
        self.last_answer_complete=int(out[0,-1]) in eos
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

    def describe_people(self, image):
        prompt = ("Count the clearly visible people. Describe at most 3 main people, at most 8 words per appearance. "
                  "Reply with ONE short JSON object only, no other text: "
                  '{"people": <number of people visible>, "characters": [{"appearance": "<short description>", '
                  '"position": "left|center|right|background"}]}')
        raw = self.ask(prompt, image=image, max_new_tokens=220)
        parsed = parse_json_object(raw, fallback=None)
        if not isinstance(parsed, dict) or not isinstance(parsed.get("characters"), list):
            record('people_model','invalid_response',response=raw)
            # A crowded frame can exhaust the small description budget. Retry
            # only the count, without lengthy descriptions, before failing.
            raw = self.ask('Count visible people. Output ONLY JSON: {"people": 0, "characters": []}. '
                           'Replace 0 with the actual number. No explanation.', image=image,max_new_tokens=60)
            parsed = parse_json_object(raw, fallback=None)
            if not isinstance(parsed,dict) or not isinstance(parsed.get('characters'),list):
                record('people_model','retry_invalid',response=raw)
                raise RuntimeError("Модель не завершила описание кадра. Повторите анализ этой сцены.")
        return parsed

    def translate_lines(self, lines):
        if len(lines)>4:
            return [text for i in range(0,len(lines),4) for text in self.translate_lines(lines[i:i+4])]
        numbered = "\n".join(f"{i + 1}| {text}" for i, text in enumerate(lines))
        prompt = ("Translate these subtitle lines from their original language into Russian. Keep the numbering "
                  "and the format 'N| text' exactly, one line per input line, short phrasing that fits the same "
                  "time. Use natural Russian that respects the source's register, not literal word-for-word English. "
                  "Translate idioms in context. Do not invent names "
                  "or change who does what. Output only the numbered lines.\n\n" + numbered)
        raw = self.ask(prompt, max_new_tokens=min(1800,max(256,int(sum(map(len,lines))*1.6)+128)))
        return parse_translation_response(lines,raw,getattr(self,'last_answer_complete',True))

    def unload(self):
        self.offloader.release()
        del self.offloader
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


class FastTranslator:
    """Text-only translator for subtitles.

    Translation Studio used to load the 7B vision-language model even though
    translation has no images. Gemma 2 2B is already bundled with WanGP,
    needs much less VRAM on an RTX 3060 and is substantially faster for this
    narrow task. The caller can fall back to VisionLanguage if the checkpoint
    is unavailable or incompatible.
    """

    def __init__(self):
        if not FAST_TRANSLATOR_FILE.is_file():
            raise FileNotFoundError(FAST_TRANSLATOR_FILE)
        from mmgp import offload
        from transformers import AutoTokenizer, Gemma2ForCausalLM
        def prefix_model_keys(state_dict, quantization_map=None, tied_weights_map=None):
            def prefix(mapping):
                if mapping is None:
                    return None
                return {key if key.startswith("model.") else f"model.{key}": value
                        for key, value in mapping.items()}
            state_dict = prefix(state_dict)
            # Gemma ties lm_head to the input embedding and the compact
            # checkpoint stores only the latter tensor.
            if "lm_head.weight" not in state_dict and "model.embed_tokens.weight" in state_dict:
                state_dict["lm_head.weight"] = state_dict["model.embed_tokens.weight"]
            return state_dict, prefix(quantization_map), prefix(tied_weights_map)
        self.tokenizer = AutoTokenizer.from_pretrained(str(FAST_TRANSLATOR_DIR), local_files_only=True)
        # The bundled Gemma checkpoint stores the tied output head only once.
        # Mark the config before MMGP inspects the state dict so lm_head shares
        # embed_tokens instead of being reported as a missing key.
        model = offload.fast_load_transformers_model(
            str(FAST_TRANSLATOR_FILE),
            modelClass=Gemma2ForCausalLM,
            defaultConfigPath=str(FAST_TRANSLATOR_DIR / "config.json"),
            default_dtype=torch.bfloat16,
            ignore_unused_weights=True,
            preprocess_sd=prefix_model_keys,
            configKwargs={"tie_word_embeddings": True},
        )
        model.eval().requires_grad_(False)
        self.model = model
        free_mib = torch.cuda.mem_get_info()[0] // 2**20
        budget = max(900, min(3600, free_mib - 1200))
        self.offloader = offload.profile(
            {"model": model}, profile_no=offload.profile_type.LowRAM_LowVRAM,
            budgets={"model": budget}, verboseLevel=0,
        )
        # MMGP's lazy loader uses an iterator for memory stamps.  Compiling
        # Gemma's forward pass makes TorchDynamo try to trace that iterator;
        # this small text-only model is fast enough in eager mode and is much
        # more reliable on 8 GB cards.
        try:
            model.forward = torch.compiler.disable(model.forward)
        except (AttributeError, RuntimeError):
            model.forward = torch._dynamo.disable(model.forward)

    def translate_lines(self, lines):
        if len(lines)>6:
            return [text for i in range(0,len(lines),6) for text in self.translate_lines(lines[i:i+6])]
        numbered = "\n".join(f"{i + 1}| {text}" for i, text in enumerate(lines))
        prompt = ("Translate every subtitle line into natural modern RUSSIAN (русский язык). Do not leave English, "
                  "French or other foreign phrases in the answer, except names. Preserve the numbering and output "
                  "exactly one line per input line in the format N| text. Do not explain anything. Keep each line short "
                  "enough for the original timing.\n\n" + numbered)
        messages = [{"role": "system", "content": "You are a professional subtitle translator. Always answer in Russian."},
                    {"role": "user", "content": prompt}]
        try:
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                      enable_thinking=False)
        except Exception as exc:
            # Gemma's bundled template does not accept a system role on some
            # Transformers builds; fold the instruction into the user prompt.
            if not isinstance(exc, TypeError) and "System role not supported" not in str(exc):
                raise
            text = self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                      tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            try:
                out = self.model.generate(**inputs, max_new_tokens=min(1600,max(256,int(sum(map(len,lines))*1.6)+128)), do_sample=False,max_time=60)
            except Exception as exc:
                # Some WanGP profiles compile the first model call with
                # TorchDynamo; MMGP's iterator-based offloader is not traceable.
                # Retry this small text-only request in eager mode.
                if "torch._dynamo" not in repr(exc) and "Unsupported method call" not in str(exc):
                    raise
                eager_generate = torch._dynamo.disable(self.model.generate)
                out = eager_generate(**inputs, max_new_tokens=min(1600,max(256,int(sum(map(len,lines))*1.6)+128)), do_sample=False,max_time=60)
        raw = self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        eos=self.model.generation_config.eos_token_id
        eos=[eos] if isinstance(eos,int) else (eos or [])
        return parse_translation_response(lines,raw,int(out[0,-1]) in eos)

    def unload(self):
        self.offloader.release()
        del self.offloader, self.model
        gc.collect()
        torch.cuda.empty_cache()


def parse_json_object(raw, fallback):
    decoder=json.JSONDecoder()
    for match in re.finditer(r'\{',raw):
        try:
            obj,_=decoder.raw_decode(raw[match.start():])
            if isinstance(obj,dict):
                return obj
        except json.JSONDecodeError:
            continue
    return fallback


def validate_russian_lines(source,translated,raw=''):
    if len(source)!=len(translated):
        raise TranslationResponseError('Переводчик вернул неверное число реплик.',['']*len(source))
    for original,value in zip(source,translated):
        common=set('a an and are as at be been better but by can cant come content could day did do does dont down even every everyone for from get go going good got great green guys had has have hello here hi hopefully how i if im in inside is it its just know let lets like live lot make many me more much my never new no not now of off oh okay on one only or other our out over people please really right saw say see she should show so some sorry stream than thank thanks that thats the their them then there these they thing think this time to too up us very want was we well were what when where which who why will with would yeah yellow yes you your youre'.split())
        allowed={word.casefold() for word in re.findall(r'[A-Za-z]{2,}',original)
                 if (word.isupper() or word[0].isupper()) and word.casefold() not in common}
        # "only fans" -> OnlyFans, "Ren fair" -> Ren Fair: a name the recogniser wrote in lower case.
        letters=re.sub(r'[^a-z]','',original.casefold())
        named=lambda word:word[0].isupper() and word.casefold() not in common and word.casefold() in letters
        unexpected=[word for word in re.findall(r'[A-Za-z]{2,}',value) if word.casefold() not in allowed and not named(word)]
        missing_russian = len(original.split())>1 and not re.search(r'[А-Яа-яЁё]',value)
        foreign_script = re.search(r'[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\u0600-\u06ff]',value)
        wordless = re.search(r'\w',original) and not re.search(r'\w',value)  # «—» is not a translation
        if not value.strip() or wordless or unexpected or missing_russian or foreign_script:
            if raw:record('translation_model','invalid_response',response=raw)
            raise TranslationResponseError('Переводчик вернул пустую или смешанную с другим языком реплику.',['']*len(source),translated)
    return translated
