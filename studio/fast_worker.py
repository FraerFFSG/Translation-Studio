"""MuseTalk 1.5 streaming inference: keep original pixels outside the lower face.

Official MuseTalk model/VAE/audio utilities are imported from the pinned vendor
checkout (MIT; vendor/MuseTalk/LICENSE and NOTICE). No MMLab/CUDA rebuild needed.
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from plugins.scene_studio.studio import pipeline as p
from plugins.scene_studio.studio.fast_assets import ROOT,VENDOR,ensure_assets,ensure_native_assets
from plugins.scene_studio.studio.worker_runner import log


class Engine:
    def __init__(self):
        import torch
        torch.set_num_threads(min(8,os.cpu_count() or 4))
        self.torch=torch
        if not torch.cuda.is_available():raise RuntimeError('MuseTalk требует CUDA GPU.')
        ensure_assets(log)
        ensure_native_assets('faces',log)
        # MuseTalk's utils/__init__.py prepends its own utils directory, which
        # also contains a preprocessing.py. Bind WanGP's package first.
        from preprocessing.face_analysis.analysis import FaceAnalysis
        sys.path.insert(0,str(VENDOR))
        from musetalk.models.vae import VAE
        from musetalk.models.unet import UNet,PositionalEncoding
        from musetalk.utils.audio_processor import AudioProcessor
        from musetalk.utils.face_parsing import FaceParsing
        from musetalk.utils.face_parsing.model import BiSeNet
        from musetalk.utils.face_parsing.resnet import Resnet18
        from transformers import WhisperModel
        log('MuseTalk: загружаю детектор лиц и модели в экономном FP16-режиме…')
        self.faces=FaceAnalysis(tasks=('detection',),det_size=(640,640))
        self.vae=VAE(str(ROOT/'models/sd-vae'),use_float16=True).vae.eval()
        self.unet=UNet(str(ROOT/'models/musetalkV15/musetalk.json'),str(ROOT/'models/musetalkV15/unet.pth'),
                       use_float16=True,device=torch.device('cuda')).model.eval()
        self.pe=PositionalEncoding().half().cuda().eval()
        self.audio=AudioProcessor(str(ROOT/'models/whisper'))
        self.whisper=WhisperModel.from_pretrained(str(ROOT/'models/whisper'),local_files_only=True).half().cuda().eval()
        # The full parsing checkpoint includes the backbone. Skip the redundant
        # legacy-tar ResNet initialization, unsupported by Torch's tensor-only
        # loader, and load the complete checkpoint strictly instead.
        class LocalFaceParsing(FaceParsing):
            def model_init(self,*args,**kwargs):
                from unittest.mock import patch
                with patch.object(Resnet18,'init_weight',lambda self,path:None):
                    net=BiSeNet('unused')
                weights=torch.load(ROOT/'models/face-parse-bisent/79999_iter.pth',map_location='cpu',weights_only=True)
                net.load_state_dict(weights,strict=True)
                return net.cuda().eval()
        self.parser=LocalFaceParsing(left_cheek_width=90,right_cheek_width=90)
        self.parser.net.half().requires_grad_(False)
        self.step=torch.tensor([0],device='cuda')
        torch.backends.cuda.matmul.allow_tf32=True
        for model in (self.unet,self.vae,self.whisper):model.requires_grad_(False)
        free=torch.cuda.mem_get_info()[0]/2**30
        self.batch_size=8 if free>4 else 4 if free>2 else 2
        log('MuseTalk: модели загружены; исходное разрешение видео сохраняется.')

    def bbox(self,frame,previous=None,mode='main'):
        import numpy as np
        boxes,kps=self.faces.detect(frame)
        if not len(boxes):return None
        if mode=='left':index=int(np.argmin((boxes[:,0]+boxes[:,2])/2))
        elif mode=='right':index=int(np.argmax((boxes[:,0]+boxes[:,2])/2))
        elif previous is not None:
            center=np.array([(previous[0]+previous[2])/2,(previous[1]+previous[3])/2])
            distances=np.linalg.norm((boxes[:,:2]+boxes[:,2:4])/2-center,axis=1)
            index=int(distances.argmin())
        else:index=int(((boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1])).argmax())
        box=boxes[index,:4]
        points=kps[index]
        bridge=float((points[:2,1].mean()+points[2,1])*.5)
        bottom=float(box[3])
        raw=np.array([box[0],max(0,2*bridge-bottom),box[2],bottom+.05*(bottom-box[1])])
        if previous is not None and mode=='main':
            # Small jitter is smoothed; large movements are followed directly.
            scale=max(1,previous[2]-previous[0])
            if np.linalg.norm(raw[:2]-np.asarray(previous[:2]))<scale*.2:
                raw=.65*raw+.35*np.asarray(previous)
        h,w=frame.shape[:2]
        x1,y1,x2,y2=map(int,raw)
        x1,x2=max(0,x1),min(w,x2)
        y1,y2=max(0,y1),min(h,y2)
        return (x1,y1,x2,y2) if x2-x1>=16 and y2-y1>=16 else None

    def render(self,entries,chunks):
        import cv2
        import numpy as np
        from PIL import Image
        torch=self.torch
        if not entries:return []
        with torch.inference_mode():
            images=np.stack([cv2.resize(frame[y1:y2,x1:x2],(256,256),interpolation=cv2.INTER_LANCZOS4)[:,:,::-1].copy()
                             for frame,(x1,y1,x2,y2),_ in entries])
            tensor=torch.from_numpy(images).permute(0,3,1,2).to('cuda',dtype=self.vae.dtype)/127.5-1
            masked=tensor.clone()
            masked[:,:,128:,:]=-1
            scale=self.vae.config.scaling_factor
            latent=torch.cat((self.vae.encode(masked).latent_dist.mode(),self.vae.encode(tensor).latent_dist.mode()),1)*scale
            audio=torch.stack([chunks[min(index,len(chunks)-1)] for _,_,index in entries])
            predicted=self.unet(latent.half(),self.step,encoder_hidden_states=self.pe(audio.half())).sample
            decoded=self.vae.decode((predicted/scale).to(self.vae.dtype)).sample
            if not torch.isfinite(decoded).all():
                log('MuseTalk: декодирование VAE переключено в FP32 для стабильности.')
                self.vae.float()
                decoded=self.vae.decode(predicted.float()/scale).sample
            if not torch.isfinite(decoded).all():raise RuntimeError('MuseTalk вернул некорректные пиксели.')
            generated=((decoded/2+.5).clamp(0,1).permute(0,2,3,1).float().cpu().numpy()*255).round().astype('uint8')
            # Parse the whole batch on GPU; transfer one byte per label rather
            # than 19 FP32 class planes for every individual frame.
            parse_input=torch.nn.functional.interpolate((tensor.half()+1)/2,size=(512,512),mode='bilinear',align_corners=False)
            mean=torch.tensor([.485,.456,.406],device='cuda',dtype=torch.float16)[None,:,None,None]
            std=torch.tensor([.229,.224,.225],device='cuda',dtype=torch.float16)[None,:,None,None]
            labels=self.parser.net((parse_input-mean)/std)[0].argmax(1).to(torch.uint8).cpu().numpy()
        results=[]
        for (frame,(x1,y1,x2,y2),_),face,parsing in zip(entries,generated,labels):
            region=(parsing==1).astype('uint8')*255
            expanded=cv2.dilate(region,self.parser.kernel,iterations=1)
            eroded=cv2.erode(expanded,self.parser.cheek_kernel,iterations=2)
            region=cv2.bitwise_and(eroded,self.parser.cheek_mask)
            region=cv2.bitwise_or(region,cv2.bitwise_and(expanded,~self.parser.cheek_mask))
            mask=(((region==255)&(parsing!=10))|np.isin(parsing,[11,12,13])).astype('float32')
            mask=cv2.resize(mask,(256,256),interpolation=cv2.INTER_LINEAR)
            mask[:120]=0
            yy,xx=np.ogrid[:256,:256]
            mask*=(((xx-128)/121)**2+((yy-189)/87)**2<=1)
            mask=cv2.GaussianBlur(mask,(15,15),4)
            alpha=cv2.resize(mask,(x2-x1,y2-y1))[:,:,None]
            patch=cv2.resize(face[:,:,::-1],(x2-x1,y2-y1),interpolation=cv2.INTER_LANCZOS4)
            result=frame.copy()
            result[y1:y2,x1:x2]=(patch*alpha+frame[y1:y2,x1:x2]*(1-alpha)).round().astype('uint8')
            results.append(result)
        return results

    def render_safe(self,entries,chunks):
        try:return self.render(entries,chunks)
        except self.torch.cuda.OutOfMemoryError:
            self.torch.cuda.empty_cache()
            self.batch_size=max(1,len(entries)//2)
            if len(entries)<=1:raise
            log('MuseTalk: уменьшаю пакет кадров для RTX 3060.')
            middle=len(entries)//2
            return self.render_safe(entries[:middle],chunks)+self.render_safe(entries[middle:],chunks)

    def scene(self,m,scene,mode='main',limit=None):
        import cv2
        import numpy as np
        import soundfile as sf
        torch=self.torch
        source=scene.get('swapped_clip') or m.data['source']
        source_info=p.ff.probe(source)
        offset=scene.get('_source_offset',0) if scene.get('swapped_clip') else scene['start']
        duration=min(scene['end']-scene['start'],limit) if limit else scene['end']-scene['start']
        fps=source_info.get('nominal_fps',source_info['fps'])
        if fps<1:raise RuntimeError('Не удалось определить частоту кадров видео.')
        width,height=source_info['width'],source_info['height']
        total=round(duration*fps)
        out=m.folder/'lipsync_fast'
        out.mkdir(exist_ok=True)
        tmp=m.folder/'musetalk_tmp'
        tmp.mkdir(exist_ok=True)
        name=scene.get('_target_name') or f"scene_{scene['id']:03d}{'_benchmark' if limit else ''}.mp4"
        target=out/name
        staged=tmp/name
        log(f'MuseTalk S{scene["id"]:02d}: извлекаю аудиопризнаки…')
        features,length=self.audio.get_audio_feature(scene.get('_feature_audio',scene['dub_audio']))
        with torch.inference_mode():
            chunks=self.audio.get_whisper_chunk(features,'cuda',torch.float16,self.whisper,length,fps=fps)
        samples,sr=sf.read(scene['dub_audio'],dtype='float32')
        if samples.ndim>1:samples=samples.mean(axis=1)
        capture=p.ff.VideoReader(source,offset,duration,fps,width,height)
        command=[p.ff.FFMPEG,'-y','-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24',
                 '-s',f'{width}x{height}','-r',str(fps),'-i','pipe:0','-i',scene['dub_audio'],
                 '-map','0:v:0','-map','1:a:0','-c:v','h264_nvenc','-preset','p4','-cq','20','-b:v','0',
                 '-c:a','aac','-b:a','192k','-t',str(duration),'-movflags','+faststart',str(staged)]
        if scene.get('_video_only'):
            command=[p.ff.FFMPEG,'-y','-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24',
                     '-s',f'{width}x{height}','-r',str(fps),'-i','pipe:0',*p.ff.video_encoder(20),
                     '-an','-t',str(duration),'-movflags','+faststart',str(staged)]
        writer=subprocess.Popen(command,stdin=subprocess.PIPE,stderr=subprocess.PIPE,stdout=subprocess.DEVNULL,creationflags=p.ff.NO_WINDOW)
        from plugins.scene_studio.studio.face_tracker import FaceTracker
        tracker=FaceTracker(self.bbox)
        pending=[]
        active=[]
        processed=missing=quiet=written=0
        started=time.monotonic()
        def flush():
            nonlocal written
            rendered=iter(self.render_safe(active,chunks))
            for frame,has_face in pending:
                writer.stdin.write((next(rendered) if has_face else frame).tobytes())
                written+=1
            active.clear()
            pending.clear()
        try:
            for index in range(total):
                ok,frame=capture.read()
                if not ok:raise RuntimeError(f'Видео завершилось на кадре {index}/{total}.')
                a=max(0,int((index/fps-.04)*sr));b=min(len(samples),int(((index+1)/fps+.04)*sr))
                speaking=b>a and float(np.sqrt(np.mean(samples[a:b]**2)))>.003
                bbox=tracker.locate(frame,index,mode) if speaking else None
                if bbox:
                    active.append((frame,bbox,index+round(scene.get('_feature_offset',0)*fps)))
                    processed+=1
                elif speaking:missing+=1
                else:quiet+=1
                pending.append((frame,bbox is not None))
                if len(active)>=self.batch_size or len(pending)>=12:flush()
                if index%max(1,round(fps*2))==0:
                    done=scene.get('_progress_offset',0)+written
                    overall=scene.get('_progress_total',total)
                    log(f'MuseTalk S{scene["id"]:02d}: готово {done}/{overall} кадров; {written/max(.01,time.monotonic()-started):.1f} кадр/с.')
            if pending:flush()
            writer.stdin.close()
            errors=writer.stderr.read().decode('utf-8',errors='replace')
            if writer.wait(timeout=60):raise RuntimeError('Кодирование MuseTalk: '+errors[-1500:])
            if not processed and not scene.get('_allow_no_face'):raise RuntimeError('Не найдено пригодного лица во время речи. Выберите другого персонажа или проверьте видео.')
            actual=p.ff.probe(staged)
            if abs(actual['duration']-duration)>.2:raise RuntimeError(f'Не совпала длительность MuseTalk: {actual["duration"]} вместо {duration}.')
            os.replace(staged,target)
        finally:
            capture.release()
            if writer.poll() is None:
                if not writer.stdin.closed:writer.stdin.close()
                writer.terminate()
                writer.wait(timeout=5)
            writer.stderr.close()
        stats=dict(seconds=round(time.monotonic()-started,2),frames=written,rendered_faces=processed,
                   no_face_frames=missing,silent_frames=quiet,width=width,height=height,fps=fps,
                   detector_calls=tracker.detections,tracked_frames=tracker.tracked,batch_size=self.batch_size)
        log(f'MuseTalk S{scene["id"]:02d} готов: {written} кадров за {stats["seconds"]} с; без лица {missing}.')
        return str(target),stats


def window_signature(source_digest,audio,face,start,end):
    digest=hashlib.sha256(f'{source_digest}|{face}|{start:.5f}|{end:.5f}|musetalk-windows-v5-batch'.encode())
    digest.update(audio.tobytes())
    return digest.hexdigest()


def render_cached_scene(engine,m,scene,face):
    import soundfile as sf
    import numpy as np
    source=scene.get('swapped_clip') or m.data['source']
    info=p.ff.probe(source)
    samples,sr=sf.read(scene['dub_audio'],dtype='float32')
    digest=p.file_digest(source)
    duration=scene['end']-scene['start']
    fps=info.get('nominal_fps',info['fps'])
    total=round(duration*fps)
    step=max(1,round(5*fps))
    chunks=scene.setdefault('lipsync_chunks',{})
    paths=[]
    aggregate=dict(rendered_windows=0,reused_windows=0,frames=0,rendered_faces=0,no_face_frames=0,silent_frames=0,detector_calls=0,tracked_frames=0)
    tmp=m.folder/'musetalk_tmp'
    tmp.mkdir(exist_ok=True)
    for first in range(0,total,step):
        start=first/fps
        end=min(total,first+step)/fps
        audio=samples[round(start*sr):round(end*sr)]
        context_start=max(0,start-.3)
        context_end=min(duration,end+.3)
        context=samples[round(context_start*sr):round(context_end*sr)]
        signature=window_signature(digest,context,face,start,end)
        key=str(first)
        entry=chunks.get(key,{})
        if entry.get('signature')==signature and Path(entry.get('file','missing')).is_file():
            aggregate['reused_windows']+=1
            stats=entry['stats']
            path=entry['file']
            log(f'MuseTalk S{scene["id"]:02d}: окно {first//step+1}/{math.ceil(total/step)} уже готово.')
        else:
            audio_path=tmp/f'audio_{scene["id"]}_{first}.wav'
            sf.write(audio_path,audio,sr,subtype='PCM_16')
            feature_path=tmp/f'features_{scene["id"]}_{first}.wav'
            sf.write(feature_path,context,sr,subtype='PCM_16')
            window=dict(scene,start=scene['start']+start,end=scene['start']+end,dub_audio=str(audio_path),
                        _source_offset=start,_target_name=f'scene_{scene["id"]:03d}_w{first}_{signature[:12]}.mp4',
                        _video_only=True,_allow_no_face=True,_feature_audio=str(feature_path),_feature_offset=start-context_start,
                        _progress_offset=first,_progress_total=total)
            path,stats=engine.scene(m,window,face)
            chunks[key]=dict(signature=signature,file=path,stats=stats)
            m.save()
            aggregate['rendered_windows']+=1
        paths.append(path)
        log(f'MuseTalk S{scene["id"]:02d}: готово {min(total,first+step)}/{total} кадров; результат окна сохранён.')
        for name in ('frames','rendered_faces','no_face_frames','silent_frames','detector_calls','tracked_frames'):
            aggregate[name]+=stats.get(name,0)
    if not aggregate['rendered_faces'] and aggregate['no_face_frames']:
        raise RuntimeError('Лицо говорящего не найдено. Выберите другое лицо в настройках липсинка.')
    joined=tmp/f'joined_{scene["id"]}.mp4'
    p.ff.concat_clips(paths,joined)
    target=m.folder/'lipsync_fast'/f'scene_{scene["id"]:03d}.mp4'
    p.ff.replace_audio(joined,scene['dub_audio'],target)
    return str(target),dict(aggregate,width=info['width'],height=info['height'],fps=fps)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('folder')
    parser.add_argument('--face',default='main',choices=['main','left','right'])
    parser.add_argument('--benchmark-seconds',type=float)
    parser.add_argument('--scenes')
    args=parser.parse_args()
    m=p.Manifest(Path(args.folder).resolve())
    selected=[s for s in m.data['scenes'] if s.get('dub_audio') and
              (not args.scenes or s['id'] in {int(value) for value in args.scenes.split(',')})]
    def signature_for(scene):
        return hashlib.sha256(f'{p.file_digest(scene["dub_audio"])}|{p.file_digest(scene.get("swapped_clip") or m.data["source"])}|{args.face}|windows-v5-batch'.encode()).hexdigest()
    if not selected:raise RuntimeError('Сначала создайте озвучку выбранных сцен.')
    if not args.benchmark_seconds and all(s.get('fast_lipsync',{}).get('signature')==signature_for(s) and Path(s.get('dubbed_clip','missing')).is_file() for s in selected):
        log('Липсинк уже готов: все участки сохранены, загрузка модели не требуется.')
        return
    engine=Engine()
    engine.torch.cuda.reset_peak_memory_stats()
    for scene in m.data['scenes']:
        if args.scenes and scene['id'] not in {int(value) for value in args.scenes.split(',')}:continue
        if not scene.get('dub_audio'):continue
        signature=signature_for(scene)
        old=scene.get('fast_lipsync',{})
        if not args.benchmark_seconds and old.get('signature')==signature and Path(scene.get('dubbed_clip','missing')).is_file():
            log(f'MuseTalk S{scene["id"]:02d}: готовый результат сохранён, пропускаю.')
            continue
        started=time.monotonic()
        target,stats=engine.scene(m,scene,args.face,args.benchmark_seconds) if args.benchmark_seconds else render_cached_scene(engine,m,scene,args.face)
        stats['seconds']=round(time.monotonic()-started,2)
        if args.benchmark_seconds:
            (m.folder/'musetalk_benchmark.json').write_text(json.dumps(dict(output=target,**stats),ensure_ascii=False,indent=2),encoding='utf-8')
            break
        scene['dubbed_clip']=target
        scene['fast_lipsync']=dict(engine='MuseTalk 1.5',signature=signature,**stats)
        m.data.pop('assembled',None)
        m.data['stages'].pop('assemble',None)
        m.data['assembly_source']=m.data['source']
        m.save()
    log(f'MuseTalk: пиковая память {engine.torch.cuda.max_memory_allocated()/2**30:.2f} ГБ.')


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8',errors='replace')
    try:main()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
