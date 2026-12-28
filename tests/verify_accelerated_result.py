"""Verify no-op cache reuse, portable CUDA, and actual Russian dubbed audio."""
import ctypes
import json
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from plugins.scene_studio.studio import pipeline as p
from plugins.scene_studio.studio.acceleration import NLLBTranslator,FasterTranscriber,CKPTS
from plugins.scene_studio.studio.models import validate_russian_lines


def main(folder):
    m=p.Manifest(Path(folder).resolve())
    path=m.folder/'verification.json'
    report=json.loads(path.read_text(encoding='utf-8'))
    final=m.data['assembled']
    digest=p.file_digest(final)
    ids=[s['id'] for s in m.data['scenes'] if s.get('dub_audio')]
    class NoGeneration:
        def submit_task(self,*args,**kwargs):raise AssertionError('Unchanged voice must not generate again')
    started=time.monotonic()
    p.stage_voice(m,NoGeneration(),ids,print)
    assert m.data['assembled']==final
    assert p.file_digest(final)==digest
    voice_seconds=round(time.monotonic()-started,2)
    started=time.monotonic()
    p.stage_fast_lipsync(m,ids,print)
    lip_seconds=round(time.monotonic()-started,2)
    assert p.file_digest(final)==digest
    report['cache_verification']=dict(success=True,voice_seconds=voice_seconds,lipsync_seconds=lip_seconds,
                                     voice_generated=0,voice_reused=sum(len(s['ru']) for s in m.data['scenes']))
    original=[seg['text'] for s in m.data['scenes'] for seg in s['segments']]
    translated=[t for s in m.data['scenes'] for t in s['ru']]
    validate_russian_lines(original,translated)
    model=None
    try:
        before=CKPTS/'nllb-200-distilled-600M/pytorch_model.bin'
        previous_size=before.stat().st_size if before.exists() else 0
        model=NLLBTranslator(log=print)
        model.translate_lines(['Hello everyone.','Thank you very much.'])
        model.unload();model=None
        report['conversion_cache_freed_bytes']=previous_size if not before.exists() else 0
        library=ctypes.WinDLL('cublas64_12.dll')
        buffer=ctypes.create_unicode_buffer(1024)
        function=ctypes.windll.kernel32.GetModuleFileNameW
        function.argtypes=[ctypes.c_void_p,ctypes.c_wchar_p,ctypes.c_uint]
        function(library._handle,buffer,len(buffer))
        report['portable_cuda_library']=buffer.value
        tmp=m.folder/'voice_tmp';tmp.mkdir(exist_ok=True)
        audio=p.ff.cut_audio(final,90,45,tmp/'russian_dub_check.wav',rate=16000)
        model=FasterTranscriber('medium',print)
        segments,info=model.model.transcribe(str(audio),vad_filter=False,beam_size=5,condition_on_previous_text=False)
        transcript=' '.join(s.text for s in segments)
        words=len(transcript.split())
        assert info.language=='ru',(info.language,transcript)
        assert words>=10,transcript
        report['dub_audio_check']=dict(success=True,language=info.language,words=words,transcript=transcript)
    finally:
        if model is not None:model.unload()
    report['quality_review']=m.data.get('quality_review')
    report['translation_fallback']=m.data.get('translation_fallback')
    report['benchmark_comparison']=json.loads((m.folder/'lipsync_benchmark_comparison.json').read_text(encoding='utf-8'))
    report['final_sha256']=digest
    report['language_validation']=dict(success=True,lines=len(translated))
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    p.clean_temp(m.folder)
    print('FINAL_VERIFICATION_OK',flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8',errors='replace')
    main(sys.argv[1])
