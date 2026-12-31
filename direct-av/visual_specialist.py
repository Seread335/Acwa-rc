"""Native X-CLIP opposite-action visual query adapter; no synthetic frames."""
import pathlib,sys,math,time,resource,json,hashlib,av,numpy as np,torch
from transformers import AutoModel,AutoProcessor
P=pathlib.Path(__file__).parent;D=P
sys.path.insert(0,str(D))
from model_adapter import enc as gemma_enc,sha,NativeTokenStore,NativeEvidenceIndex,digest
XREV='a2e27a78a2b5d802e894b8a1ef14f3a8ce490963';XSHA='abf286e8cdd0612761c3e42d3a55eca998382dfa67a04a0f3fdcdfa4f150cdbb'
GREV='f9972ac22e696a105c482202646979e33e4b5a1e';GSHA='197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79'
def load_xclip(path):
 assert digest(pathlib.Path(path)/'model.safetensors')==XSHA
 m=AutoModel.from_pretrained(path,local_files_only=True,torch_dtype=torch.float32).eval();p=AutoProcessor.from_pretrained(path,local_files_only=True);return m,p
def load_gemma(path):
 assert digest(pathlib.Path(path)/'model.safetensors')==GSHA
 m=AutoModel.from_pretrained(path,local_files_only=True,torch_dtype=torch.float32).eval();p=AutoProcessor.from_pretrained(path,local_files_only=True);return m,p
def decode_source(path):
 with av.open(str(path)) as c:p=np.asarray([float(v.pts*v.time_base) for v in c.decode(video=0)],dtype=np.float64)
 assert len(p) and np.all(np.diff(p)>0)
 raw=[];tl=[];n=0;sr=0
 with av.open(str(path)) as c:
  if c.streams.audio:
   for f in c.decode(audio=0):
    assert f.pts is not None
    a=f.to_ndarray();x=a.T if f.format.is_planar else a.reshape(-1,len(f.layout.channels))
    assert len(x)==f.samples
    if raw:assert x.dtype==raw[0].dtype and x.shape[1]==raw[0].shape[1] and sr==f.sample_rate
    sr=f.sample_rate;tl.append([n,n+len(x),float(f.pts*f.time_base)]);n+=len(x);raw.append(x.copy())
 origin=min(p[0],tl[0][2]) if tl else p[0];p-=origin;tl=np.array(tl,np.float64).reshape(-1,3)
 if len(tl):tl[:,2]-=origin
 return p,np.concatenate(raw) if raw else np.empty((0,0),np.int16),tl,sr,float(origin)
def choices(p,span,n):
 lo,hi=span;eligible=np.flatnonzero((p>=lo)&(p<hi));assert len(eligible)>=n
 target=lo+(np.arange(n)+.5)*(hi-lo)/n
 # Select nearest distinct physical samples, in chronological order.
 ix=np.array([eligible[np.argmin(abs(p[eligible]-t))] for t in target])
 assert len(set(ix.tolist()))==n and np.all(np.diff(ix)>0)
 return ix
def extract(path,ix):
 want=set(int(x) for x in ix);out={}
 with av.open(str(path)) as c:
  for j,v in enumerate(c.decode(video=0)):
   if j in want:out[j]=v.to_ndarray(format='rgb24');want.remove(j)
   if not want:break
 assert not want
 return np.stack([out[int(j)] for j in ix])
def xclip_encode(model,proc,pix,queries):
 assert len(pix)==8
 st=time.perf_counter();inp=proc(text=queries,videos=list(pix),return_tensors='pt',padding=True);assert tuple(inp['pixel_values'].shape)==(1,8,3,224,224)
 inp={k:v for k,v in inp.items() if isinstance(v,torch.Tensor)};prep=time.perf_counter()-st;st=time.perf_counter()
 with torch.inference_mode():o=model(**inp,return_dict=True)
 inf=time.perf_counter()-st
 def a(x):return x.detach().cpu().numpy().copy()
 out={'video_embeds':a(o.video_embeds),'text_embeds':a(o.text_embeds),'logits_per_video':a(o.logits_per_video),'logits_per_text':a(o.logits_per_text),'logit_scale':a(model.logit_scale.exp()),'vision_last_hidden':a(o.vision_model_output.last_hidden_state),'vision_pool':a(o.vision_model_output.pooler_output),'mit_last_hidden':a(o.mit_output.last_hidden_state),'mit_pool':a(o.mit_output.pooler_output),'text_last_hidden':a(o.text_model_output.last_hidden_state),'text_pool':a(o.text_model_output.pooler_output),'input_ids':a(inp['input_ids']),'attention_mask':a(inp['attention_mask'])}
 assert np.isfinite(out['logits_per_video']).all()
 return out,out['logits_per_video'][0].tolist(),{'prepare_s':prep,'model_s':inf,'input_pixel_shape':list(inp['pixel_values'].shape),'input_pixel_sha':sha(a(inp['pixel_values'])),'saved_shapes':{k:list(v.shape) for k,v in out.items()}}
def gemma_image(model,proc,pix):
 st=time.perf_counter();inp=proc(images=pix,return_tensors='pt');inp={k:v for k,v in inp.items() if isinstance(v,torch.Tensor)};prep=time.perf_counter()-st;store={}
 def cap(mod,args,out):store['vision_projected']=out.detach().cpu().numpy().copy()
 hook=model.embed_vision.register_forward_hook(cap);st=time.perf_counter()
 with torch.inference_mode():
  o=model(**inp,return_dict=True);h=o.last_hidden_state.float();mask=inp['attention_mask'].unsqueeze(-1).to(h.dtype);e=torch.nn.functional.normalize((h*mask).sum(1)/mask.sum(1),dim=-1)
 inf=time.perf_counter()-st;hook.remove()
 store.update({'last_hidden_state':o.last_hidden_state.detach().cpu().numpy().copy(),'attention_mask':inp['attention_mask'].numpy(),'input_ids':inp['input_ids'].numpy(),'native_embedding':e.detach().cpu().numpy()})
 return store,e.cpu().numpy(),{'prepare_s':prep,'model_s':inf,'input_shapes':{k:list(v.shape) for k,v in inp.items()},'saved_shapes':{k:list(v.shape) for k,v in store.items()}}
