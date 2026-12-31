"""Direct file-to-native-evidence encoders. No ASR, no text description intermediary.
Video XCLIP uses eight actual temporal frames per supplied window, not every frame semantically.
Preserve original encoder output arrays and wave/sample/frame provenance; the learned bridge reads pooled outputs.
"""
import pathlib,sys,json,hashlib,time,resource
import numpy as np,torch,av,soundfile as sf
from transformers import AutoModel,AutoProcessor
from torch.nn.utils.rnn import pad_sequence
P=pathlib.Path(__file__).resolve().parent;ROOT=P.parent
from core import EvidenceMemory,Runtime,WEIGHTS,digest,sha,write
from audio_memory import AudioMemory
XCLIP_SHA='abf286e8cdd0612761c3e42d3a55eca998382dfa67a04a0f3fdcdfa4f150cdbb'
class VideoEncoder:
 def __init__(self,path):
  assert digest(path/'model.safetensors')==XCLIP_SHA
  self.m=AutoModel.from_pretrained(path,local_files_only=True,dtype=torch.float32).eval();self.p=AutoProcessor.from_pretrained(path,local_files_only=True);self.params=sum(x.numel() for x in self.m.parameters());assert self.params==196585729
 def frames(self,path,lo,hi):
  with av.open(str(path)) as c:pts=np.array([float(f.pts*f.time_base) for f in c.decode(video=0)],np.float64)
  if len(pts)<8 or not np.all(np.diff(pts)>0):raise ValueError('insufficient actual monotonic frames')
  origin=pts[0];pts-=origin;ii=np.flatnonzero((pts>=lo)&(pts<=hi))
  if len(ii)<8:raise ValueError('window has fewer than eight distinct actual frames')
  targets=lo+(hi-lo)*(np.arange(8)+.5)/8;ix=np.asarray([ii[np.argmin(abs(pts[ii]-s))] for s in targets])
  if len(set(ix))!=8:raise ValueError('window does not support eight distinct temporal selections')
  want=set(ix.tolist());pix={}
  with av.open(str(path)) as c:
   for j,f in enumerate(c.decode(video=0)):
    if j in want:pix[j]=f.to_ndarray(format='rgb24');want.remove(j)
    if not want:break
  assert not want
  return pts,origin,ix,np.stack([pix[j] for j in ix])
 @torch.inference_mode()
 def features(self,path,lo,hi):
  t=time.perf_counter();pts,origin,ix,pix=self.frames(path,lo,hi);de=time.perf_counter()-t;t=time.perf_counter();inp=self.p(videos=list(pix),return_tensors='pt')['pixel_values'];assert tuple(inp.shape)==(1,8,3,224,224);pre=time.perf_counter()-t;t=time.perf_counter()
  v=self.m.vision_model(pixel_values=inp.reshape(-1,3,224,224),return_dict=True);f=self.m.visual_projection(v.pooler_output).view(1,8,-1);h=self.m.mit(f,return_dict=True);pool=h.pooler_output
  d={k:x.detach().cpu().numpy().copy() for k,x in [('vision_last_hidden',v.last_hidden_state),('vision_pool',v.pooler_output),('frame_projection',f),('mit_last_hidden',h.last_hidden_state),('mit_pool',pool)]}
  d.update(indices=ix,all_pts=pts,origin=np.asarray(origin),pixel_sha=np.asarray([sha(x) for x in pix]),input_sha=np.asarray(sha(inp.numpy())))
  return d,d['mit_pool'][0],dict(decode_s=de,preprocess_s=pre,encoder_s=time.perf_counter()-t,frames=len(pts),selected=8)
class WaveformEncoder:
 def __init__(self,path):
  self.impl=AudioMemory(path,threads=5);self.params=self.impl.parameters;assert self.params==27293041
 @torch.inference_mode()
 def features(self,path):
  if sf.info(path).subtype!='PCM_16':raise ValueError('This verified audio path requires PCM_16; refuses silent quantization of other formats.')
  t=time.perf_counter();pcm,sr=sf.read(path,dtype='int16',always_2d=True);wave=pcm.astype(np.float32)/32768.;de=time.perf_counter()-t
  t=time.perf_counter();item=self.impl.prep((torch.from_numpy(wave.T.copy()),sr));pack={k:pad_sequence([v],batch_first=True) for k,v in item.items()};pre=time.perf_counter()-t
  d={f'input_{k}':v.detach().cpu().numpy().copy() for k,v in pack.items()};d.update(pcm=pcm,sample_rate=np.asarray(sr),sample_bounds=np.asarray([0,len(pcm)],np.int64))
  # Capture the actual final unpooled ViT representation in the same forward pass.
  tower=self.impl.model.audio;vit=tower.encoder.vit
  def hook(name):
   def f(module,inputs,out):
    if isinstance(out,torch.Tensor):d[name]=out.detach().cpu().numpy().copy()
   return f
  handles=[vit.norm.register_forward_hook(hook('audio_last_hidden')),vit.register_forward_hook(hook('vit_pool')),tower.register_forward_hook(hook('audio_projected'))]
  t=time.perf_counter()
  try:pool=self.impl.model.encode_audio(pack,normalize=True).cpu().numpy().copy()
  finally:
   for h in handles:h.remove()
  enc=time.perf_counter()-t;d['normalized_pool']=pool
  assert all(k in d for k in ['audio_last_hidden','vit_pool','audio_projected'])
  return d,pool[0],dict(decode_s=de,preprocess_s=pre,encoder_s=enc,samples=len(pcm),sample_rate=sr)
