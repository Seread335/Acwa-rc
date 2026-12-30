"""Experimental EPIC-SOUNDS annotation onset/activity model, direct audio (no ASR).
This is not a sound-category, speech, direction, or silence detector. Only 24 kHz stereo S16LE.
"""
from .runtime import peak_kib
import hashlib,json,time,wave
from pathlib import Path
import numpy as np
FS=24000;N=600;HOP=240;FFT=1024;HIST=24000;QUERY=2400;EARLY=47
TASKS=('annotation_onset_in_previous_0.5s','annotation_active_at_query_minus_0.25s')
def sha(p):return hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
def melbank():
 freq=np.fft.rfftfreq(FFT,1/FS);mel=lambda x:2595*np.log10(1+x/700);imel=lambda x:700*(10**(x/2595)-1);edges=imel(np.linspace(mel(125),mel(11000),66));bank=np.stack([np.maximum(0,np.minimum((freq-a)/(b-a),(c-freq)/(c-b))) for a,b,c in zip(edges,edges[1:],edges[2:])]).T;bank/=bank.sum(0);return bank
def extract_pcm(pcm):
 if pcm.ndim!=2 or pcm.shape[1]!=2 or pcm.dtype!=np.int16 or len(pcm)<N:raise ValueError('Expected actual 24kHz stereo signed-16 PCM; no resampling or channel duplication')
 ix=np.arange(0,len(pcm)-N+1,HOP);log=[];rat=[];rms=[];flux=[];prev=None;bank=melbank()
 for ii in np.array_split(ix,max(1,int(np.ceil(len(ix)/512)))):
  y=pcm[ii[:,None]+np.arange(N)[None,:]].astype(float)/32768;w=y*np.hanning(N)[None,:,None];power=abs(np.fft.rfft(w,n=FFT,axis=1))**2
  melpow=np.einsum('nfc,fm->nmc',power,bank);log.append(np.log1p(melpow.mean(2)));rat.append(np.log((melpow[:,:,0]+1e-8)/(melpow[:,:,1]+1e-8)));rms.append(np.log(np.sqrt(np.mean(y*y,axis=(1,2)))+1e-8))
  norm=power.mean(2);norm/=norm.sum(1,keepdims=True)+1e-12;diff=np.empty(len(norm));diff[1:]=np.linalg.norm(np.diff(norm,axis=0),axis=1);diff[0]=np.nan if prev is None else np.linalg.norm(norm[0]-prev);prev=norm[-1];flux.append(diff)
 return dict(start_sample=ix,end_sample=ix+N,logmel=np.concatenate(log).astype(np.float32),stereo_logratio=np.concatenate(rat).astype(np.float32),logrms=np.concatenate(rms).astype(np.float32),flux=np.concatenate(flux).astype(np.float32))
def read_wav(p):
 with wave.open(str(p),'rb') as w:
  if (w.getframerate(),w.getnchannels(),w.getsampwidth(),w.getcomptype())!=(FS,2,2,'NONE'):raise ValueError('Expected real stereo PCM WAV 24kHz signed 16-bit; unsupported formats intentionally not converted')
  n=w.getnframes();b=w.readframes(n)
 if len(b)!=n*4:raise ValueError('truncated wav')
 return np.frombuffer(b,dtype='<i2').reshape(-1,2)
def validate_features(r):
 st=r['start_sample'];en=r['end_sample'];n=len(st)
 if st.shape!=(n,) or en.shape!=(n,) or n<98 or st[0]!=0 or not np.array_equal(en,st+N) or not np.all(np.diff(st)==HOP):raise ValueError('invalid or short actual STFT timestamps')
 for k,sh in [('logmel',(n,64)),('stereo_logratio',(n,64)),('logrms',(n,)),('flux',(n,))]:
  a=r[k];assert a.shape==sh and a.dtype==np.float32
  if k=='flux':
   if not np.isnan(a[0]) or not np.isfinite(a[1:]).all():raise ValueError('invalid native flux')
  elif not np.isfinite(a).all():raise ValueError('invalid native feature')
def window(r,t):
 # t must be integer query in samples aligned to 0.1s; no future or made-up first delta.
 if t%QUERY or t<HIST:raise ValueError('query must align to 0.1 second with one full second history')
 idx=np.flatnonzero((r['start_sample']>=t-HIST)&(r['end_sample']<=t))
 if len(idx)!=98 or not np.all(np.diff(idx)==1):raise ValueError('query missing full actual 1 second history')
 j=idx[1:];mel=r['logmel'][j];delta=np.maximum(mel-r['logmel'][idx[:-1]],0);a=np.concatenate([mel,r['stereo_logratio'][j],r['logrms'][j,None],r['flux'][j,None],delta],1)
 if a.shape!=(97,194) or not np.isfinite(a).all() or int(np.sum(r['end_sample'][j]<=t-12000))!=EARLY:raise ValueError('invalid real causal feature')
 return a
def summary(x):
 early=x[:,:EARLY].mean(1);q=x[:,EARLY:];recent=q.mean(1);return np.concatenate([early,recent,q.max(1),q[:,-1],recent-early],1)
def sig(v):return 1/(1+np.exp(-np.clip(v,-40,40)))
class AudioEventModel:
 def __init__(self,mode='linear',path=None):
  if mode not in ('linear','temporal'):raise ValueError('select linear or temporal')
  self.mode=mode;self.path=Path(path or Path(__file__).parent/'models/audio_events.npz')
  with np.load(self.path,allow_pickle=False) as w:
   self.mu=w['mu'].copy();self.sd=w['sd'].copy();self.p={k:w[mode+'_'+k].copy() for k in (('w','b','u','c') if mode=='temporal' else ('coef','bias'))}
  self.params=sum(a.size for a in self.p.values())
 def predict(self,x):
  if x.ndim!=3 or x.shape[1:]!=(97,194) or not np.isfinite(x).all():raise ValueError('expected causal native feature tensor [n,97,194]')
  z=np.clip((x.astype(np.float32)-self.mu)/self.sd,-10,10)
  if self.mode=='linear':return sig(summary(z[:,:,128:194])@self.p['coef'].T+self.p['bias'])
  h=np.maximum(0,z@self.p['w']+self.p['b']);return sig(summary(h)@self.p['u']+self.p['c'])
def run(out,features=None,wav_path=None,mode='linear',expected_sha=None,limit=None):
 if (features is None)==(wav_path is None):raise ValueError('exactly one feature archive or PCM WAV required')
 p=Path(features or wav_path);out=Path(out);out.mkdir(parents=True,exist_ok=True);start=time.perf_counter();cpu=time.process_time();source_sha=sha(p)
 if expected_sha and source_sha!=expected_sha:raise ValueError('source file hash mismatch')
 if wav_path:r=extract_pcm(read_wav(p));kind='native_pcm_waveform'
 else:
  with np.load(p,allow_pickle=False) as f:r={k:f[k] for k in ('start_sample','end_sample','logmel','stereo_logratio','logrms','flux')}
  kind='previously_extracted_native_features'
 validate_features(r);times=np.arange(HIST,(int(r['end_sample'][-1])//QUERY)*QUERY+1,QUERY,dtype=np.int64)
 if limit is not None:times=times[:limit]
 if len(times)==0:raise ValueError('no complete causal histories')
 model=AudioEventModel(mode);scores=[];from .state import WorldState
 state=WorldState('native_audio_annotation_event');rows=[]
 for t in times:
  x=window(r,int(t));p0=model.predict(x[None])[0];scores.append(p0)
  scene=dict(query_sample=int(t),history_start_sample=int(t-HIST),query_s=float(t/FS),onset_probability=float(p0[0]),annotation_activity_probability=float(p0[1]),task_names=list(TASKS),source_sha256=source_sha,mode=mode,source_kind=kind,model_params=model.params,uncertainty='experimental annotation probabilities; absence of annotation is not silence; activity target is 0.25s before query; no speech transcription, class, source location or overlap count')
  rows.append(state.step(float(t/FS),[],scene_update={'audio_annotation_event':scene},scene_summary=scene))
 np.savez_compressed(out/'audio-events.npz',query_sample=times,probability=np.stack(scores));(out/'world-state.json').write_text(json.dumps(rows,indent=2));report=dict(wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu,peak_kib=peak_kib(),queries=len(times),source_kind=kind,source_sha256=source_sha,weight_sha256=sha(model.path),model_params=model.params,mode=mode,tasks=list(TASKS));(out/'runtime.json').write_text(json.dumps(report,indent=2));return report
