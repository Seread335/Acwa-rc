"""ACWA Perception Memory Core: typed immutable evidence and frozen model-specific bridges.

This runtime operates on verified, already encoded features, not raw media. Source encoders
remain replaceable; learned SmolLM2 bridges cannot be attached to unrelated LLMs unchanged.
"""
import pathlib,json,hashlib,re,time,resource
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM,AutoTokenizer
P=pathlib.Path(__file__).resolve().parent
BASE='5add75159f88e63660dfb28b1e1ae8edebf5211f1c8196534426b84aeb6985fe'
MODEL='5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c'
WEIGHTS={'video':'026b7c13c9179bd7c48462d2b8b36ad1b162742854fc1f59c04c377c8a246b47','audio':'61e29803b0f463e84ddc9ed627f60cc88ed78eaf8ffeddc97f9e3ece81e7de01','spatial':'d6d91bfb18a1180b0b6f4e93b2305e22b7281dfdfdb03c7641473b518f0fcbb1'}
SHAPES={'video':(512,), 'audio':(224,), 'spatial':(2,8)}
CAN=['Which object is more to the left? Answer:','Which object is more to the right? Answer:','Which object is closer to the camera? Answer:','Which object is farther from the camera? Answer:']
TYPED='Spatial relation answer:'
def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2))
def memory_sha(m):
 h=hashlib.sha256()
 for k,p in m.named_parameters():
  q=p.detach().cpu();b=q.to(torch.bfloat16)
  if not torch.equal(q,b.to(q.dtype)):raise ValueError('base weights changed')
  h.update(k.encode());h.update(b.contiguous().view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
class NativeBridge(nn.Module):
 def __init__(self,d,n,h,rms):super().__init__();self.norm=nn.LayerNorm(d);self.proj=nn.Linear(d,n*h);self.n=n;self.h=h;self.rms=rms
 def forward(self,x):return F.rms_norm(self.proj(self.norm(x)).reshape(-1,self.n,self.h),(self.h,))*self.rms
class SpatialBridge(nn.Module):
 def __init__(self,h,rms):super().__init__();self.net=nn.Sequential(nn.Linear(1,64),nn.GELU(),nn.Linear(64,2*h));self.h=h;self.rms=rms
 def forward(self,x):return F.rms_norm(self.net(x).reshape(-1,2,self.h),(self.h,))*self.rms
class EvidenceMemory:
 """Exact typed tensor storage. Metadata has provenance, never target answers."""
 def __init__(self,path):
  self.path=pathlib.Path(path);self.manifest=json.load(open(self.path/'manifest.json'));self.z=np.load(self.path/'native.npz',allow_pickle=False)
  if digest(self.path/'native.npz')!=self.manifest['file_sha']:raise ValueError('memory file integrity')
  if set(self.z.files)!={k for k,v in self.manifest['records'].items() if v['status']=='observed'}:raise ValueError('memory index mismatch')
 @classmethod
 def create(cls,path,records,arrays):
  path=pathlib.Path(path);path.mkdir(exist_ok=False,parents=True)
  for k,meta in records.items():
   if meta['status']=='observed':
    a=arrays[k]
    if a.dtype!=np.float32 or a.shape!=SHAPES[meta['modality']] or not np.isfinite(a).all():raise ValueError('feature contract')
    meta.update(dtype=a.dtype.str,shape=list(a.shape),feature_sha=sha(a))
   elif k in arrays:raise ValueError('missing evidence cannot have tensor')
  np.savez(path/'native.npz',**arrays);write(path/'manifest.json',dict(schema='acwa/typed-evidence/1',file_sha=digest(path/'native.npz'),records=records))
  return cls(path)
 def get(self,key,kind):
  meta=self.manifest['records'].get(key)
  if meta is None:return None
  if meta['modality']!=kind:raise TypeError('evidence modality mismatch')
  if meta['status']!='observed':return None
  a=self.z[key]
  if a.dtype.str!=meta['dtype'] or list(a.shape)!=meta['shape'] or sha(a)!=meta['feature_sha']:raise ValueError('record integrity')
  return a.copy()
class Runtime:
 def __init__(self,model_path,weight_paths,memory,dtype=torch.float32):
  torch.set_num_threads(5)
  if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
  self.mem=memory;model_path=pathlib.Path(model_path)
  if digest(model_path/'model.safetensors')!=MODEL:raise ValueError('unexpected base checkpoint')
  self.m=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,dtype=dtype,device_map={'':'cpu'},attn_implementation='sdpa',low_cpu_mem_usage=True).eval().requires_grad_(False)
  self.t=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
  if memory_sha(self.m)!=BASE:raise ValueError('unexpected base parameters')
  h=self.m.config.hidden_size;rms=float(self.m.get_input_embeddings().weight.float().square().mean().sqrt())
  self.b={'video':NativeBridge(512,4,h,rms),'audio':NativeBridge(224,2,h,rms),'spatial':SpatialBridge(h,rms)}
  for k,v in self.b.items():
   if digest(weight_paths[k])!=WEIGHTS[k]:raise ValueError('unexpected '+k+' checkpoint')
   v.load_state_dict(load_file(weight_paths[k]));v.eval().requires_grad_(False)
  self.ids=[self.t.encode(' '+x,add_special_tokens=False)[0] for x in ['first','second']]
 def spatial_margin(self,x,axis,polarity):
  if axis not in (0,1) or polarity not in (0,1):raise ValueError('axis/polarity required')
  col=(0,2)[axis];return np.float32((x[1,col]-x[0,col])*(1-2*polarity))
 @torch.inference_mode()
 def ask(self,kind,key,prompt,*,control_text=False):
  if kind not in ('video','audio'):raise ValueError('use spatial method')
  x=None if control_text else self.mem.get(key,kind)
  if x is None and not control_text:return {'status':'unknown','reason':'missing_observation'}
  em=self.m.get_input_embeddings();p=em(torch.tensor(self.t.encode(prompt,add_special_tokens=False))).unsqueeze(0)
  if x is not None:p=torch.cat([self.b[kind](torch.from_numpy(x[None,:])).to(p.dtype),p],dim=1)
  am=torch.ones(p.shape[:2],dtype=torch.long)
  l=self.m(inputs_embeds=p,attention_mask=am,use_cache=False,return_dict=True).logits[0,-1].float().numpy().copy()
  g=self.m.generate(inputs_embeds=p,attention_mask=am,max_new_tokens=8 if kind=='audio' else 6,do_sample=False,pad_token_id=self.t.pad_token_id or self.t.eos_token_id)[0].tolist()
  return {'status':'observed' if x is not None else 'text_control','logits_sha':sha(l),'first_id':int(l.argmax()),'tokens':g,'text':self.t.decode(g,skip_special_tokens=True)}
 @torch.inference_mode()
 def spatial(self,keys,axis,polarity,prompt=TYPED,*,control_text=False,margin_limit=None):
  # Same batched path as e299. Missing results remain unknown.
  if margin_limit is not None and (not np.isfinite(margin_limit) or margin_limit<=0):raise ValueError('invalid adapter margin limit')
  rows=[];ix=[];mm=[];results=[{'status':'unknown','reason':'missing_observation'} for _ in keys];em=self.m.get_input_embeddings()
  p=em(torch.tensor(self.t.encode(prompt,add_special_tokens=False),dtype=torch.long))
  for j,key in enumerate(keys):
   x=None if control_text else self.mem.get(key,'spatial')
   if x is None and not control_text:continue
   margin=None if x is None else self.spatial_margin(x,axis,polarity);mm.append(margin);ix.append(j)
   if x is None:rows.append(p)
   else:
    v=margin if margin_limit is None else np.float32(np.clip(margin,-margin_limit,margin_limit))
    rows.append(torch.cat([self.b['spatial'](torch.tensor([[v]],dtype=torch.float32))[0].to(p.dtype),p],0))
  if not rows:return results
  lens=torch.tensor([len(v) for v in rows]);z=nn.utils.rnn.pad_sequence(rows,batch_first=True);mask=torch.arange(z.shape[1])[None,:]<lens[:,None]
  hs=self.m.model(inputs_embeds=z,attention_mask=mask.long(),use_cache=False,return_dict=True).last_hidden_state
  logits=self.m.lm_head(hs[torch.arange(len(rows)),lens-1]).float().numpy().copy()
  for j,l,margin in zip(ix,logits,mm):
   first=int(l.argmax());results[j]=dict(status='text_control' if control_text else 'observed',logits_sha=sha(l),first_id=first,word=self.t.decode([first],skip_special_tokens=True).strip().lower(),restricted=int(l[self.ids].argmax()),margin_m=None if margin is None else float(margin))
   if margin_limit is not None and margin is not None:results[j]['adapter_margin_m']=float(np.float32(np.clip(margin,-margin_limit,margin_limit)))
  return results
 def stats(self):
  return dict(base=sum(p.numel() for p in self.m.parameters()),bridges={k:sum(p.numel() for p in v.parameters()) for k,v in self.b.items()},dtype=str(self.m.dtype),base_sha=memory_sha(self.m))
