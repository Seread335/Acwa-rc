"""Experimental ACWA audio memory. Uses frozen CLAP2-XXS and exact time-indexed local waveform features.
No ASR, no external inference API; query scores are relative similarity, not calibrated event presence.
"""
import pathlib,json,time,hashlib,subprocess,math,resource,argparse
import numpy as np,torch,open_clip,soundfile as sf
from torch.nn.utils.rnn import pad_sequence
from safetensors.torch import load_file
ROOT=pathlib.Path(__file__).resolve().parent
MODEL_SHA='6d431770e34c278dbfdebc227da16729a406a2e667a75c9899f926794017176a'
MODEL_REV='2557ac6ae340055f69cf6c2213899a123817d776'
def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def zscore(x):return (x-x.mean())/max(float(x.std()),1e-6)
def normalize(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)
def decode(path):
 # WAVE/FLAC native decoded waveform and sample rate; for video/audio containers, FFmpeg extracts actual audio.
 path=pathlib.Path(path)
 if path.suffix.lower() in ('.wav','.flac','.ogg'):
  w,sr=sf.read(path,dtype='float32',always_2d=True);offset=0.
 else:
  meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(path)]))
  a=next(s for s in meta['streams'] if s['codec_type']=='audio');v=next((s for s in meta['streams'] if s['codec_type']=='video'),None)
  offset=float(a.get('start_time',0))-float(v.get('start_time',0) if v else 0);sr=int(a['sample_rate']);ch=int(a['channels'])
  raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-map','0:a:0','-f','f32le','-'])
  w=np.frombuffer(raw,'<f4').copy().reshape(-1,ch)
 if not np.isfinite(w).all() or len(w)<round(.16*sr):raise ValueError('Need finite actual audio of at least 0.16 seconds.')
 return w,sr,offset
def audio_bounds(n,sr):
 b=list(range(0,n,sr//2));b.append(n)
 if len(b)>2 and b[-1]-b[-2]<round(.16*sr):b.pop(-2)
 f=np.array(list(zip(b[:-1],b[1:])),np.int64)
 return f,np.array([[f[j,0],f[min(j+3,len(f)-1),1]] for j in range(0,len(f),4)],np.int64)
class AudioMemory:
 def __init__(self,modeldir=ROOT/'models'/'xxs',threads=4):
  torch.set_num_threads(threads)
  modeldir=pathlib.Path(modeldir).resolve()
  if digest(modeldir/'open_clip_model.safetensors')!=MODEL_SHA:raise ValueError('Wrong or corrupted model checkpoint.')
  identifier='local-dir:'+str(modeldir);st=time.perf_counter()
  self.model,prep=open_clip.create_model_from_pretrained(identifier);self.prep=prep();self.tokenizer=open_clip.get_tokenizer(identifier)
  self.model.load_state_dict(load_file(modeldir/'open_clip_model.safetensors'),strict=True);self.model.eval()
  self.parameters=sum(p.numel() for p in self.model.parameters());self.load_s=time.perf_counter()-st
 @torch.inference_mode()
 def embed(self,w,sr,windows):
  out=[];pre_s=0.;model_s=0.
  for i in range(0,len(windows),32):
   st=time.perf_counter()
   items=[self.prep((torch.from_numpy(w[a:b].T.copy()),sr)) for a,b in windows[i:i+32]]
   pack={k:pad_sequence([x[k] for x in items],batch_first=True) for k in items[0]};pre_s+=time.perf_counter()-st;st=time.perf_counter()
   out.append(self.model.encode_audio(pack,normalize=True).cpu().numpy());model_s+=time.perf_counter()-st
  return np.concatenate(out),pre_s,model_s
 def ingest(self,path,cache):
  path=pathlib.Path(path);cache=pathlib.Path(cache);cache.mkdir(parents=True,exist_ok=True)
  if (cache/'manifest.json').exists() and json.load(open(cache/'manifest.json'))['source_sha256']!=digest(path):raise ValueError('Use a new cache for a different recording.')
  st=time.perf_counter();w,sr,offset=decode(path);fine,group=audio_bounds(len(w),sr)
  fv,fp,fe=self.embed(w,sr,fine);gv,gp,ge=self.embed(w,sr,group)
  p=cache/'audio-memory.npz';np.savez_compressed(p,fine=fv,group=gv,fine_samples=fine,group_samples=group,sample_rate=sr)
  m=dict(source_sha256=digest(path),actual_pcm_sha256=hashlib.sha256(w.astype('<f4').tobytes()).hexdigest(),audio_stream_offset_s=offset,channels=w.shape[1],sample_rate=sr,source_samples=len(w),audio_duration_s=len(w)/sr,fine_tokens=len(fine),coarse_tokens=len(group),encoder_parameters=self.parameters,model_revision=MODEL_REV,model_sha256=MODEL_SHA,cache_sha256=digest(p),load_s=self.load_s,preprocess_s=fp+gp,encoder_s=fe+ge,ingest_s=time.perf_counter()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  (cache/'manifest.json').write_text(json.dumps(m,indent=2));return m
 @torch.inference_mode()
 def query(self,cache,text,method='context',top=3):
  cache=pathlib.Path(cache);meta=json.load(open(cache/'manifest.json'));p=cache/'audio-memory.npz'
  if digest(p)!=meta['cache_sha256'] or meta['model_sha256']!=MODEL_SHA:raise ValueError('Cache metadata/checksum mismatch.')
  if not text.strip():raise ValueError('Supply an English natural-language sound description.')
  st=time.perf_counter();z=np.load(p);q=self.model.encode_text(self.tokenizer([text]),normalize=True).cpu().numpy()[0]
  f=z['fine']@q;g=z['group']@q;groups=np.arange(len(f))//4
  s=f if method=='fine' else (zscore(f)+zscore(g[groups]))/2
  order=np.argsort(-s,kind='stable')[:top];sr=int(z['sample_rate']);offset=meta['audio_stream_offset_s']
  return dict(query=text,method=method,intervals=[dict(start_s=float(z['fine_samples'][j,0]/sr+offset),end_s=float(z['fine_samples'][j,1]/sr+offset),relative_score=float(s[j]),direct_cosine=float(f[j])) for j in order],query_s=time.perf_counter()-st,model_load_s=self.load_s,note='Ranks candidate intervals; relative score is not calibrated, and does not establish that the sound exists. Audio-only, no source identity or 3D claim.')
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('ingest','search'));p.add_argument('--input');p.add_argument('--cache',required=True);p.add_argument('--text');p.add_argument('--modeldir',default=str(ROOT/'models'/'xxs'));p.add_argument('--method',choices=('fine','context'),default='context');p.add_argument('--top',type=int,default=3);a=p.parse_args();m=AudioMemory(a.modeldir)
 if a.command=='ingest':
  if not a.input:p.error('--input required')
  r=m.ingest(a.input,a.cache)
 else:
  if not a.text:p.error('--text required')
  r=m.query(a.cache,a.text,a.method,a.top)
 print(json.dumps(r,indent=2))
if __name__=='__main__':main()
