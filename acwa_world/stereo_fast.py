"""Exact-output specialization of fixed/current calibrated stereo.
The learned feature pipeline is intentionally unchanged. No inferred value feeds raw history.
"""
from .runtime import peak_kib
from pathlib import Path
import json,time,zipfile
import numpy as np,cv2
from .stereo import matcher,match,unproject,project,digest
from .state import WorldState
def positive_lower_median(z,shape):
 if not z:return np.zeros(shape,np.float32)
 if len(z)==1:return z[0]
 a,b=z[:2]
 lo=np.minimum(np.where(a>0,a,np.inf),np.where(b>0,b,np.inf))
 if len(z)==2:return np.where(np.isfinite(lo),lo,0).astype(np.float32)
 c=z[2];lo=np.minimum(lo,np.where(c>0,c,np.inf));all3=(a>0)&(b>0)&(c>0)
 med=np.maximum(np.minimum(a,b),np.minimum(np.maximum(a,b),c))
 return np.where(all3,med,np.where(np.isfinite(lo),lo,0)).astype(np.float32)
class FastStereoMemory:
 def __init__(self,recording_id,mode='fixed'):
  if mode not in ('fixed','current'):raise ValueError('fast path only supports ordinary policies')
  self.state=WorldState(recording_id);self.hist=[];self.mode=mode;self.ms={n:matcher(n) for n in (16,64)}
 def step(self,t,l,r,K,R,T,base,hashes):
  if l.ndim!=2 or r.shape!=l.shape or l.dtype!=np.uint8 or r.dtype!=np.uint8:raise ValueError('native rectified grayscale uint8 pairs required')
  if self.state.t is not None and t<=self.state.t:raise ValueError('nonmonotonic time')
  if K.shape!=(3,3) or not np.isfinite(K).all() or min(K[0,0],K[1,1],base)<=0 or not np.isfinite(base) or R.shape!=(3,3) or T.shape!=(3,) or not np.isfinite(T).all() or not np.allclose(R@R.T,np.eye(3),atol=1e-4) or np.linalg.det(R)<.999:raise ValueError('invalid calibration')
  a=match(l,r,self.ms[16],16);b=match(l,r,self.ms[64],64);d=np.where(b>0,b,a);fb=K[0,0]*base
  self.hist=[v for v in self.hist if t-v[1]<=4]
  prior=positive_lower_median([project(W,K,R,T,fb,d.shape) for W,ht,pos in self.hist],d.shape)
  q=d.copy() if self.mode=='current' else np.where((d>0)&(prior>0),(d+prior)/2,d)
  W=unproject(d,K,R,T,fb);self.hist.insert(0,(W,t,-T@R));self.hist=self.hist[:3]
  summary=dict(current_valid=int((d>0).sum()),prior_valid=int((prior>0).sum()),fused=int(((d>0)&(prior>0)).sum()) if self.mode=='fixed' else 0,model_params=0,kind='estimated',unknown=int((q<=0).sum()),disparity_units='pixels',coordinate_frame='camera; supplied estimated world-to-camera poses',source_hashes=hashes,history_frames=len(self.hist))
  frame=self.state.step(t,[],scene_update={'history':self.hist,'current_disparity':d,'estimated_disparity':q,'historical_disparity':prior},scene_summary=summary)
  return q,d,prior,frame
def save_npz_lossless(path,arrays,level=1):
 # Exactly the same NPY representations, lower ZIP DEFLATE effort. Larger archive may result.
 with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=level,allowZip64=True) as z:
  for name,a in arrays.items():
   with z.open(name+'.npy','w',force_zip64=True) as f:np.lib.format.write_array(f,np.asanyarray(a),allow_pickle=False)
def run(manifest,root,out,mode='fixed',limit=None,compression=1):
 rows=json.loads(Path(manifest).read_text())['rows'];root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(2);memory=FastStereoMemory('calibrated-stereo',mode);start=time.perf_counter();cpu=time.process_time();qs=[];ds=[];ps=[];logs=[];decode=compute=0.
 for row in rows[:limit]:
  t=time.perf_counter();paths=[root/row[key] for key in ('left','right')];hashes=[digest(p) for p in paths]
  if hashes!=row['sha256']:raise ValueError('source image hash mismatch')
  l,r=[cv2.imread(str(p),cv2.IMREAD_GRAYSCALE) for p in paths]
  if l is None or r is None:raise ValueError('failed to decode physical input')
  decode+=time.perf_counter()-t;t=time.perf_counter()
  q,d,p,frame=memory.step(float(row['timestamp_s']),l,r,*map(np.asarray,(row['K'],row['R'],row['T'])),float(row['baseline_m']),hashes)
  frame['scene']['policy']=mode;qs.append(q);ds.append(d);ps.append(p);logs.append(frame);compute+=time.perf_counter()-t
 if not qs:raise ValueError('empty input')
 t=time.perf_counter();arrays=dict(estimated_disparity=np.stack(qs),current_disparity=np.stack(ds),historical_disparity=np.stack(ps));save_npz_lossless(out/'stereo.npz',arrays,compression);(out/'world-state.json').write_text(json.dumps(logs,indent=2));serialize=time.perf_counter()-t
 report=dict(frames=len(qs),wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu,peak_kib=peak_kib(),policy=mode,model_params=0,weight_sha256=None,implementation='fast_exact',compression_level=compression,decode_hash_s=decode,compute_s=compute,serialize_s=serialize,output_bytes=(out/'stereo.npz').stat().st_size)
 (out/'runtime.json').write_text(json.dumps(report,indent=2));return report
