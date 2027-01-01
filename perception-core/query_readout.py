"""Pinned, locally extracted text-side readout for existing AV evidence. No new weights or quantization."""
import pathlib,hashlib,json,shutil,types,time
import numpy as np,torch,open_clip
from torch import nn
from torch.nn import functional as F
from transformers import XCLIPConfig,XCLIPTextModel,AutoTokenizer
from open_clip.model import _build_text_tower
from safetensors import safe_open
from safetensors.torch import save_file,load_file
X='abf286e8cdd0612761c3e42d3a55eca998382dfa67a04a0f3fdcdfa4f150cdbb'
A='6d431770e34c278dbfdebc227da16729a406a2e667a75c9899f926794017176a'
SUBSET={'xclip':'c4fa689ee26d65117169442992cb6d00b06d527c8c02bd68297f29906b45a7b5','clap':'232ad981d0d2ed500006b1912a4e0cde6f6152733aeb4906f0a307991d0e6a6a'}
ARRAYS={'xclip':'37e8014457c559bc60772561128e8586edaa7e7c9ef020be8c22d4c393d9230f','clap':'bc6379fb5dee406f1c944b67367f994fbfc6aeaf60fd5a6f2a5730dbc284d5e8'}
FILES={'xclip': {'preprocessor_config.json': 'c14b2b5c8f26a754df62235ba79d1ca63cfdd9b3de76ee688e4a30ea1e5c6986', 'README.md': '5b4c29da30c14c41dadc2320cedb68d7bc30147aa171c04ce8d3d7b8acf8da91', 'special_tokens_map.json': 'c4864a9376a8401918425bed71fc14fc0e81f9b59ec45c1cf96cccb2df508eac', 'tokenizer.json': 'a75dc79c6ec004a7e2d346c20e0af8d29aa2b251ea356964718aef8b8f052e80', 'merges.txt': 'f526393189112391ce6f9795d4695f704121ce452c3aad1f5335cc41337eba85', 'vocab.json': '5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363', 'config.json': '13bb919d1ef16f3b80b03cdf5c575d688dfafd21d12566849cc557b00e058ce3', 'tokenizer_config.json': '7e28810d55aafb02f6b216f05fa1208a4aac62abf794796288a70314eed5ddf3'}, 'clap': {'open_clip_config.json': '312339902dced5935bf90f0491abf9ce964f3321906db54bd189fda05edd32a3', 'README.md': '2471c9b8ce44f229e7824b067b8ea92785a12ab39debd9a7755ecb1b8bdaa5f8', 'tokenizer.json': 'ea41bbe8b758ffe23143019ea39cfa21b3c92223fa28b04055932f60266ff5f8', 'open_clip_tiktoken/r50k_base.json': '0172ba9f641bb36aa5741bc3263a03f157e8d4bf84daf216b7491074edf5026f', 'open_clip_tiktoken/r50k_base.tiktoken': '306cd27f03c1a714eca7108e03d66b7dc042abe8c258b44c199a7ed9838dd930', 'tokenizer_config.json': '10aa2b147ea5d1129b6aa8a726f985abb94880233b93bfe82787050aab6be1b1'}}
def dig(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sha(x):return hashlib.sha256(x.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
def extract(src,out,kind):
 src=pathlib.Path(src);out=pathlib.Path(out);out.mkdir(exist_ok=False,parents=True)
 checkpoint=src/('model.safetensors' if kind=='xclip' else 'open_clip_model.safetensors')
 assert dig(checkpoint)==(X if kind=='xclip' else A)
 prefixes=('text_model.','text_projection.','visual_projection.') if kind=='xclip' else ('text.',)
 with safe_open(checkpoint,framework='pt',device='cpu') as f:
  z={k:f.get_tensor(k).contiguous() for k in f.keys() if k.startswith(prefixes)}
 save_file(z,str(out/'readout.safetensors'))
 files={}
 for name,expected in FILES[kind].items():
  source=src/name;assert dig(source)==expected
  target=out/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target);files[name]=digest=dig(target);assert digest==expected
 assert dig(out/'readout.safetensors')==SUBSET[kind]
 m=dict(kind=kind,original_checkpoint_sha=dig(checkpoint),subset_sha=dig(out/'readout.safetensors'),files=files,arrays={k:dict(shape=list(v.shape),dtype=str(v.dtype),sha=sha(v),elements=v.numel()) for k,v in z.items()})
 (out/'readout-manifest.json').write_text(json.dumps(m,indent=2));return m
def read(path,kind):
 p=pathlib.Path(path);m=json.load(open(p/'readout-manifest.json'));assert m['kind']==kind and m['original_checkpoint_sha']==(X if kind=='xclip' else A)
 assert dig(p/'readout.safetensors')==m['subset_sha']==SUBSET[kind]
 assert hashlib.sha256(json.dumps(m['arrays'],sort_keys=True,separators=(',',':')).encode()).hexdigest()==ARRAYS[kind]
 assert m['files']==FILES[kind]
 for k,h in m['files'].items():assert dig(p/k)==h
 z=load_file(p/'readout.safetensors');assert set(z)==set(m['arrays']) and all(list(v.shape)==m['arrays'][k]['shape'] and str(v.dtype)==m['arrays'][k]['dtype'] for k,v in z.items());return p,z
class XReadout(nn.Module):
 def __init__(self,path):
  super().__init__();p,z=read(path,'xclip');c=XCLIPConfig.from_pretrained(p,local_files_only=True)
  with torch.device('meta'):
   self.text_model=XCLIPTextModel(c.text_config);self.text_projection=nn.Linear(c.text_config.hidden_size,c.projection_dim,bias=False);self.visual_projection=nn.Linear(c.vision_config.hidden_size,c.projection_dim,bias=False)
  # The original checkpoint can include the legacy nonpersistent position_ids buffer.
  expected=self.state_dict()
  for k in set(z)-set(expected):
   assert k=='text_model.embeddings.position_ids' and torch.equal(z[k],torch.arange(z[k].numel(),dtype=z[k].dtype).reshape(z[k].shape))
   self.text_model.embeddings.position_ids=z.pop(k)
  self.load_state_dict(z,strict=True,assign=True);self.eval().requires_grad_(False)
  assert all(not a.is_meta for a in (*self.parameters(),*self.buffers()))
  self.tokenizer=AutoTokenizer.from_pretrained(p,local_files_only=True)
class AReadout(nn.Module):
 def __init__(self,path):
  super().__init__();p,z=read(path,'clap');c=json.load(open(p/'open_clip_config.json'))['model_cfg'];
  with torch.device('meta'):self.text=_build_text_tower(c['embed_dim'],c['text_cfg'])
  self.load_state_dict(z,strict=True,assign=True);self.text.rope.inv_freq=self.text.rope._compute_inv_freq(torch.device('cpu'));self.eval().requires_grad_(False)
  assert all(not a.is_meta for a in (*self.parameters(),*self.buffers()))
  self.tokenizer=open_clip.get_tokenizer('local-dir:'+str(p.resolve()))
 def encode_text(self,text,normalize=False):
  x=self.text(text);return F.normalize(x,dim=-1) if normalize else x
def load(x,a):
 t=time.perf_counter();m=XReadout(x);c=AReadout(a);models=(m,types.SimpleNamespace(tokenizer=m.tokenizer),types.SimpleNamespace(model=c,tokenizer=c.tokenizer))
 return models,time.perf_counter()-t
