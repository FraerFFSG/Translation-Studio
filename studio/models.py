import gc
import json
import re
from pathlib import Path

import torch

from .ffmpeg_tools import WGP_ROOT

CKPTS = WGP_ROOT / "ckpts"
QWEN_DIR = CKPTS / "Qwen2.5-VL-7B-Instruct"
QWEN_FILE = QWEN_DIR / "Qwen2.5-VL-7B-Instruct_quanto_bf16_int8.safetensors"
WHISPER_DIR = CKPTS / "whisper"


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
        self.processor = AutoProcessor.from_pretrained(str(QWEN_DIR), local_files_only=True)
        model = offload.fast_load_transformers_model(
            str(QWEN_FILE),
            modelClass=Qwen2_5_VLForConditionalGeneration,
            defaultConfigPath=str(QWEN_DIR / "config.json"),
            default_dtype=torch.bfloat16,
            ignore_unused_weights=True,
        )
        model.eval().requires_grad_(False)
        self.model = model
        offload.profile({"model": model}, profile_no=offload.profile_type.HighRAM_HighVRAM, verboseLevel=0)

    def ask(self, prompt, image=None, max_new_tokens=300):
        content = ([{"type": "image"}] if image is not None else []) + [{"type": "text", "text": prompt}]
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image] if image is not None else None, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

    def describe_people(self, image):
        prompt = ("Look at this video frame. Reply with JSON only, no other text: "
                  '{"people": <number of people visible>, "characters": [{"appearance": "<short description>", '
                  '"position": "left|center|right|background"}]}')
        raw = self.ask(prompt, image=image, max_new_tokens=300)
        return parse_json_object(raw, fallback={"people": None, "characters": [], "raw": raw})

    def translate_lines(self, lines):
        numbered = "\n".join(f"{i + 1}| {text}" for i, text in enumerate(lines))
        prompt = ("Translate these subtitle lines from their original language into Russian. Keep the numbering "
                  "and the format 'N| text' exactly, one line per input line, short phrasing that fits the same "
                  "time. Output only the numbered lines.\n\n" + numbered)
        raw = self.ask(prompt, max_new_tokens=min(1500, 60 * len(lines) + 200))
        result = {}
        for line in raw.splitlines():
            match = re.match(r"\s*(\d+)\s*\|\s*(.*)", line)
            if match:
                result[int(match.group(1))] = match.group(2).strip()
        return [result.get(i + 1, "") for i in range(len(lines))]

    def unload(self):
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


def parse_json_object(raw, fallback):
    match = re.search(r"\{.*\}", raw, re.S)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return fallback
