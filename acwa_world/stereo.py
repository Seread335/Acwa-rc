"""Generic causal calibrated stereo input; current and historical estimates distinguished."""
from .runtime import peak_kib
import hashlib,json,time
from pathlib import Path
import numpy as np
import cv2
from .state import WorldState
from .stereo_model import StereoModel,FEATURES
def digest(p):return hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
def matcher(n):return cv2.StereoSGBM_create(0,n,5,200,800,1,0,10,50,2,cv2.STEREO_SGBM_MODE_SGBM_3WAY)
def match(l,r,m,n):
 d=m.compute(l,r).astype(np.float32)/16;u=np.arange(l.shape[1])[None,:]
 return np.where((d>0)&(u>=n)&(d<=u),d,0).astype(np.float32)
def unproject(d,K,R,T,fb):
 v,u=np.nonzero(d>0);z=(fb/d[v,u]).astype(np.float32)
 C=np.column_stack(((u-K[0,2])*z/K[0,0],(v-K[1,2])*z/K[1,1],z)).astype(np.float32)
 return ((C-T.astype(np.float32))@R.astype(np.float32)).astype(np.float32)
def project(W,K,R,T,fb,hw):
 C=W@R.astype(np.float32).T+T.astype(np.float32);C=C[C[:,2]>0];z=C[:,2];u=np.rint(K[0,0]*C[:,0]/z+K[0,2]);v=np.rint(K[1,1]*C[:,1]/z+K[1,2]);h,w=hw;ok=(u>=0)&(u<w)&(v>=0)&(v<h)
 idx=v[ok].astype(np.int64)*w+u[ok].astype(np.int64);res=np.zeros(h*w,np.float32);np.maximum.at(res,idx,(fb/z[ok]).astype(np.float32));return res.reshape(hw)
def photo(l,r,d):
 v,u=np.indices(d.shape);x=np.rint(u-d).astype(np.int32);ok=(d>0)&(x>=0)&(x<d.shape[1]);cost=np.where(ok,abs(l.astype(np.float32)-r[v,np.clip(x,0,d.shape[1]-1)].astype(np.float32)),255)
 return cv2.boxFilter(cost,-1,(3,3))
class StereoMemory:
 def __init__(self,recording_id,model=None):
  self.state=WorldState(recording_id);self.hist=[];self.model=model;self.ms={n:matcher(n) for n in (16,64)}
 def features(self,t,l,r,K,R,T,base):
  if l.ndim!=2 or r.shape!=l.shape or l.dtype!=np.uint8 or r.dtype!=np.uint8:raise ValueError('native rectified grayscale uint8 pairs required')
  if self.state.t is not None and t<=self.state.t:raise ValueError('nonmonotonic time')
  if K.shape!=(3,3) or not np.isfinite(K).all() or min(K[0,0],K[1,1],base)<=0 or not np.isfinite(base) or R.shape!=(3,3) or T.shape!=(3,) or not np.isfinite(T).all() or not np.allclose(R@R.T,np.eye(3),atol=1e-4) or np.linalg.det(R)<.999:raise ValueError('invalid calibration')
  a=match(l,r,self.ms[16],16);b=match(l,r,self.ms[64],64);d=np.where(b>0,b,a);fb=K[0,0]*base;h,w=d.shape
  self.hist=[q for q in self.hist if t-q[1]<=4]
  if self.hist:
   z=np.stack([project(W,K,R,T,fb,d.shape) for W,ht,pos in self.hist]);n=(z>0).sum(0);sort=np.sort(np.where(z>0,z,np.inf),axis=0);med=np.take_along_axis(sort,np.maximum((n-1)//2,0)[None],axis=0)[0];med=np.where(n>0,med,0).astype(np.float32);last=z[0];spread=z.max(0)-np.where(n>0,sort[0],0);age=((z>0)*np.array([t-ht for W,ht,pos in self.hist])[:,None,None]).sum(0)/np.maximum(n,1);motion=np.linalg.norm(-T@R-self.hist[0][2])
  else:med=np.zeros_like(d);last=med;n=med;spread=med;age=med;motion=0.
  texture=cv2.boxFilter(abs(cv2.Sobel(l,cv2.CV_32F,1,0,ksize=3))/8+abs(cv2.Sobel(l,cv2.CV_32F,0,1,ksize=3))/8,-1,(3,3))
  v,u=np.indices(d.shape,dtype=np.float32)
  x=np.stack((d,med,last,d-med,n/3,spread,age,photo(l,r,d),photo(l,r,med),texture,np.full_like(d,motion),u/max(w-1,1),v/max(h-1,1)),axis=-1).astype(np.float32)
  return x
 def step(self,t,l,r,K,R,T,base,hashes):
  x=self.features(t,l,r,K,R,T,base);d=x[...,0];prior=x[...,1];q=d.copy() if self.model is None else self.model.predict(x)
  W=unproject(d,K,R,T,K[0,0]*base);self.hist.insert(0,(W,t,-T@R));self.hist=self.hist[:3]
  summary=dict(current_valid=int((d>0).sum()),prior_valid=int((prior>0).sum()),fused=int(((d>0)&(prior>0)).sum()) if self.model else 0,model_params=self.model.params if self.model else 0,kind='estimated',unknown=int((q<=0).sum()),disparity_units='pixels',coordinate_frame='camera; supplied estimated world-to-camera poses',source_hashes=hashes,history_frames=len(self.hist))
  frame=self.state.step(t,[],scene_update={'history':self.hist,'current_disparity':d,'estimated_disparity':q,'historical_disparity':prior},scene_summary=summary)
  return q,x,frame
def run(manifest,root,out,seed=11,ordinary=False,limit=None):
 rows=json.loads(Path(manifest).read_text())['rows'];root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(2);memory=StereoMemory('calibrated-stereo',None if ordinary else StereoModel(seed));start=time.perf_counter();cpu=time.process_time();qs=[];ds=[];ps=[];logs=[]
 for row in rows[:limit]:
  paths=[root/row[key] for key in ('left','right')];hashes=[digest(p) for p in paths]
  if hashes!=row['sha256']:raise ValueError('source image hash mismatch')
  l,r=[cv2.imread(str(p),cv2.IMREAD_GRAYSCALE) for p in paths]
  q,x,frame=memory.step(float(row['timestamp_s']),l,r,*map(np.asarray,(row['K'],row['R'],row['T'])),float(row['baseline_m']),hashes)
  qs.append(q);ds.append(x[...,0].copy());ps.append(x[...,1].copy());logs.append(frame)
 np.savez_compressed(out/'stereo.npz',estimated_disparity=np.stack(qs),current_disparity=np.stack(ds),historical_disparity=np.stack(ps))
 (out/'world-state.json').write_text(json.dumps(logs,indent=2))
 report=dict(frames=len(qs),wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu,peak_kib=peak_kib(),model_params=memory.model.params if memory.model else 0)
 (out/'runtime.json').write_text(json.dumps(report,indent=2));return report
