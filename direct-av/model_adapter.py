import pathlib,json,hashlib,time,sys,resource,math,os
import torch,numpy as np,av
from scipy.signal import resample_poly
from transformers import AutoModel,AutoProcessor
P=pathlib.Path(__file__).parent;sys.path.insert(0,str(P/'native'))
from acwa_native import NativeTokenStore,NativeEvidenceIndex
from acwa_native.store import digest
torch.set_num_threads(5);torch.set_num_interop_threads(1)
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def load_media(path):
 with av.open(str(path)) as c:
  p=np.asarray([float(v.pts*v.time_base) for v in c.decode(video=0)])
 assert len(p)>0 and (np.diff(p)>0).all()
 with av.open(str(path)) as c:
  raw=[];timeline=[];n=0
  for f in c.decode(audio=0):
   a=f.to_ndarray();x=a.T if f.format.is_planar else a.reshape(-1,len(f.layout.channels));assert len(x)==f.samples and f.pts is not None
   timeline.append([n,n+len(x),float(f.pts*f.time_base)]);n+=len(x);raw.append(x.copy());sr=f.sample_rate
 raw=np.concatenate(raw);tl=np.array(timeline)
 assert len(raw)>0 and np.isfinite(raw).all();assert np.max(np.abs(tl[1:,2]-tl[:-1,2]-(tl[:-1,1]-tl[:-1,0])/sr))<1/sr
 origin=min(p[0],tl[0,2]);p-=origin;tl[:,2]-=origin
 return p,raw,tl,sr,origin
def media_crop(path,p,raw,tl,sr,lo,hi):
 targets=lo+np.arange(.25,hi-lo,.5);ix=np.array([int(np.argmin(abs(p-t))) for t in targets]);assert len(np.unique(ix))==len(ix)==4 and np.all(abs(p[ix]-targets)<.1) and np.all((p[ix]>=lo)&(p[ix]<hi))
 want=set(ix.tolist());frames=[]
 with av.open(str(path)) as c:
  for j,v in enumerate(c.decode(video=0)):
   if j in want:frames.append(v.to_ndarray(format='rgb24'))
   if j>=ix[-1]:break
 pix=np.stack(frames);assert len(pix)==4
 l=round((lo-tl[0,2])*sr);r=round((hi-tl[0,2])*sr);assert l>=0 and r<=len(raw) and r>l
 a=raw[l:r]
 if a.dtype.kind=='f':a=a.astype(np.float32)
 elif a.dtype.kind=='i':a=(a.astype(np.float64)/(2**(8*a.dtype.itemsize-1))).astype(np.float32)
 else:raise ValueError(a.dtype)
 # native encoder mono/16k requirement, source raw remains exact.
 g=math.gcd(sr,16000);pcm16=resample_poly(a.mean(axis=1),16000//g,sr//g).astype(np.float32);assert len(pcm16)==32000 and np.isfinite(pcm16).all()
 return pix,ix,pcm16,l,r
def enc(model,proc,mode,pix=None,pcm=None,text=None):
 kw=dict(return_tensors='pt')
 if mode in ('video','joint'):kw.update({'videos':pix,'videos_kwargs':{'do_sample_frames':False,'return_metadata':True}})
 if mode in ('audio','joint'):kw.update({'audio':pcm,'audio_kwargs':{'sampling_rate':16000}})
 if text is not None:kw['text']=text
 # Explicit placeholders only; no semantic question or answer attached to media.
 if mode=='joint':kw['text']='<|video|> <|audio|>'
 st=time.perf_counter();inputs=proc(**kw)
 # Some processors return metadata; model accepts tensor features only.
 inputs={k:v for k,v in inputs.items() if isinstance(v,torch.Tensor)}
 dt=time.perf_counter()-st;store={}
 hs=[]
 for name,module in [('vision_projected',getattr(model,'embed_vision',None)),('audio_projected',getattr(model,'embed_audio',None))]:
  if module is not None:
   def capture(module,args,out,name=name):store[name]=out.detach().cpu().numpy().copy()
   hs.append(module.register_forward_hook(capture))
 st=time.perf_counter()
 with torch.inference_mode():
  o=model(**inputs,return_dict=True);h=o.last_hidden_state.float();mask=inputs['attention_mask'].unsqueeze(-1).to(h.dtype);e=torch.nn.functional.normalize((h*mask).sum(1)/mask.sum(1),dim=-1)
 for k in hs:k.remove()
 elapsed=time.perf_counter()-st
 store.update({'last_hidden_state':o.last_hidden_state.detach().cpu().numpy().copy(),'attention_mask':inputs['attention_mask'].numpy(),'input_ids':inputs['input_ids'].numpy(),'native_embedding':e.detach().cpu().numpy()})
 if o.audio_hidden_states is not None:store['audio_valid_projected']=o.audio_hidden_states.detach().cpu().numpy().copy()
 if 'num_frames_per_video' in inputs:store['num_frames_per_video']=inputs['num_frames_per_video'].numpy();assert store['num_frames_per_video'].tolist()==[4]
 assert e.shape[-1]==768 and np.isfinite(store['native_embedding']).all()
 return store,e.cpu().numpy(),{'prepare_s':dt,'model_s':elapsed,'input_shapes':{k:list(v.shape) for k,v in inputs.items()},'saved_shapes':{k:list(v.shape) for k,v in store.items()}}
