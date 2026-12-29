"""Pinned MuseTalk inference assets; reuse WanGP's installed Torch stack."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from .ffmpeg_tools import WGP_ROOT

ROOT=WGP_ROOT/'ckpts'/'musetalk'
VENDOR=Path(__file__).resolve().parents[1]/'vendor'/'MuseTalk'
VENDOR_COMMIT='69963839c0cdb66f63a6530c98a329dc3015138b'
REVISION='b32b9e5e6dcb70f4c9206ca35d094a6e9eec5975'


def ensure_vendor(log=print):
    """MuseTalk's own code is not part of this repository: one pinned commit of it is fetched the first time lips are synchronised."""
    if (VENDOR/'musetalk/models/unet.py').is_file():return
    import io,shutil,zipfile,requests
    log('Загружаю код MuseTalk с GitHub…')
    try:
        answer=requests.get(f'https://github.com/TMElyralab/MuseTalk/archive/{VENDOR_COMMIT}.zip',timeout=(20,120))
        answer.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f'Не удалось загрузить код MuseTalk с GitHub ({type(exc).__name__}). Проверьте интернет и повторите или снимите галочку «Синхронизировать губы».') from exc
    part=VENDOR.with_name('MuseTalk.part')
    shutil.rmtree(part,ignore_errors=True)
    with zipfile.ZipFile(io.BytesIO(answer.content)) as archive:
        for item in archive.infolist():
            path=item.filename.partition('/')[2]
            if item.is_dir() or not path.startswith(('musetalk/','LICENSE','NOTICE')):continue
            target=(part/path).resolve()
            if not target.is_relative_to(part.resolve()):raise RuntimeError('Архив MuseTalk повреждён.')
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(archive.read(item))
    if not (part/'musetalk/models/unet.py').is_file():raise RuntimeError('В архиве MuseTalk нет нужных файлов.')
    shutil.rmtree(VENDOR,ignore_errors=True)
    part.replace(VENDOR)


def ensure_assets(log=print):
    from huggingface_hub import hf_hub_download
    ensure_vendor(log)
    jobs=[
        ('TMElyralab/MuseTalk','musetalkV15/musetalk.json',ROOT/'models',REVISION),
        ('TMElyralab/MuseTalk','musetalkV15/unet.pth',ROOT/'models',REVISION),
        *[('stabilityai/sd-vae-ft-mse',name,ROOT/'models/sd-vae',None)
          for name in ('config.json','diffusion_pytorch_model.bin')],
        *[('openai/whisper-tiny',name,ROOT/'models/whisper',None)
          for name in ('config.json','pytorch_model.bin','preprocessor_config.json')],
        *[('ManyOtherFunctions/face-parse-bisent',name,ROOT/'models/face-parse-bisent',None)
          for name in ('79999_iter.pth','resnet18-5c106cde.pth')],
    ]
    def fetch(job):
        repo,name,target,revision=job
        if (target/name).is_file():return
        log(f'Загрузка MuseTalk: {name}…')
        hf_hub_download(repo,filename=name,local_dir=str(target),revision=revision)
        log(f'Загрузка MuseTalk: {name} готов.')
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch,jobs))
    return ROOT


def ensure_native_assets(kind,log=print):
    from huggingface_hub import hf_hub_download
    files={'faces':['face_analysis/scrfd_10g_fp16.safetensors'],
           'voices':['speaker_separator/pyannote_segmentation_3.0_fp32.safetensors',
                     'speaker_separator/eres2net_base_3dspeaker_16k_bf16.safetensors']}[kind]
    for name in files:
        if not (WGP_ROOT/'ckpts'/name).is_file():
            log(f'Загружаю модель анализа: {name}…')
            hf_hub_download('DeepBeepMeep/Wan2.1',filename=name,local_dir=str(WGP_ROOT/'ckpts'))

