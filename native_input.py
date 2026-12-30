import json,hashlib,subprocess,pathlib,math,av,numpy as np,torch
from transformers import Qwen2_5OmniProcessor
FPS=1.0
MAX_PIXELS=64*28*28
def sha(b):return hashlib.sha256(b).hexdigest()
def decode(p):
 p=pathlib.Path(p);meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(p)]))
 vs=next(s for s in meta['streams'] if s['codec_type']=='video'); au=next(s for s in meta['streams'] if s['codec_type']=='audio')
 offset=float(au.get('start_time',0))-float(vs.get('start_time',0))
 assert abs(offset)<.075,('nontrivial stream offset; alignment requires explicit handling',offset)
 frames=[];times=[];idx=[];hashes=[];first=None;target=0.
 with av.open(str(p)) as c:
  for i,f in enumerate(c.decode(video=0)):
   if f.time is None:raise ValueError('no actual source PTS')
   if first is None:first=float(f.time)
   t=float(f.time)-first
   if t+1e-9>=target:
    a=f.to_ndarray(format='rgb24');frames.append(a);times.append(t);idx.append(i);hashes.append(sha(a.tobytes()));target+=1/FPS
 dur=float(vs['duration']);audio=subprocess.check_output(['ffmpeg','-v','error','-i',str(p),'-map','0:a:0','-ar','16000','-ac','1','-f','f32le','-'])
 wave=np.frombuffer(audio,'<f4').copy();assert np.isfinite(wave).all() and len(wave)>0
 return dict(path=str(p),frames=np.stack(frames),times=times,frame_indices=idx,pixel_sha256=hashes,source_sha256=sha(p.read_bytes()),waveform_sha256=sha(audio),wave=wave,video_duration=dur,audio_start_relative_video=offset,native_decoded_frames=i+1,actual_sample_count=len(frames),audio_samples=len(wave),audio_sample_rate=16000,source_dimensions=[int(vs['height']),int(vs['width'])],max_pts_grid_delta_s=float(np.max(abs(np.asarray(times)-np.arange(len(times))/FPS))))
def prompt(proc,q,mode):
    content=[]
    if mode in ('combined','video'):content.append({'type':'video','video':'actual_video_input'})
    if mode=='audio':content.append({'type':'audio','audio':'actual_audio_input'})
    content.append({'type':'text','text':q})
    msg=[{'role':'system','content':[{'type':'text','text':'You are a helpful assistant. Answer using the supplied real sensory input.'}]},{'role':'user','content':content}]
    return proc.apply_chat_template(msg,add_generation_prompt=True,tokenize=False)
def process(proc,d,q,mode):
    args={'text':[prompt(proc,q,mode)],'return_tensors':'pt','padding':True}
    if mode in ('combined','video'):
       args['videos']=[d['frames']]
       args['videos_kwargs']={'size':{'shortest_edge':4*28*28,'longest_edge':MAX_PIXELS},'do_sample_frames':False,'fps':FPS,'use_audio_in_video':mode=='combined'}
    if mode in ('combined','audio'):args['audio']=[d['wave']]
    return proc(**args)
if __name__=='__main__':
 p=Qwen2_5OmniProcessor.from_pretrained('model',local_files_only=True)
 d=decode('data/video_9253.mp4');q=json.load(open('data/questions.json'))['video_9253']['questions'][0];s=q['question']+'\n'+'\n'.join(f'{a}. {b}' for a,b in zip('ABC',q['options']))+'\nAnswer with only the letter A, B, or C.'
 print({k:v for k,v in d.items() if k not in ('frames','wave','pixel_sha256')})
 for mode in ('combined','video','audio','question'):
  x=process(p,d,s,mode);print(mode,{k:tuple(v.shape) if hasattr(v,'shape') else v for k,v in x.items()},flush=True)
