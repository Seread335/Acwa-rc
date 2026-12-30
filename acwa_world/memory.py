"""Causal five-frame physical memory for calibrated native depth, based on 1.21.99."""
import numpy as np
from .state import WorldState
from .depth_model import DepthModel
def unproject(z,c,K,pose):
 v,u=np.indices(z.shape);ok=np.isfinite(z)&(z>0);d=z[ok];fx,fy,cx,cy=K
 cam=np.column_stack(((u[ok]-cx)*d/fx,(v[ok]-cy)*d/fy,d));R,T=pose
 return (cam-T)@R,c[ok]
def warp(P,C,K,pose,shape=(192,256)):
 R,T=pose;cam=P@R.T+T;valid=cam[:,2]>0;idx=np.flatnonzero(valid);cam=cam[valid];fx,fy,cx,cy=K;h,w=shape
 uf=np.rint(fx*cam[:,0]/cam[:,2]+cx);vf=np.rint(fy*cam[:,1]/cam[:,2]+cy)
 valid=np.isfinite(uf)&np.isfinite(vf)&(uf>=0)&(uf<w)&(vf>=0)&(vf<h)
 u=uf[valid].astype(np.int32);v=vf[valid].astype(np.int32);cam=cam[valid];idx=idx[valid]
 valid=(u%2==0)&(v%2==0);pix=(v[valid]//2)*((w+1)//2)+u[valid]//2;z=cam[valid,2];idx=idx[valid]
 order=np.lexsort((z,pix));pix=pix[order];z=z[order];idx=idx[order];first=np.r_[True,pix[1:]!=pix[:-1]] if len(pix) else np.zeros(0,bool)
 out=np.zeros((((h+1)//2)*((w+1)//2),2),np.float32);out[pix[first],0]=z[first];out[pix[first],1]=C[idx[first]]
 return out.reshape((h+1)//2,(w+1)//2,2)
def summaries(W,ages):
 D=W[...,0];C=W[...,1];valid=D>0;n=valid.sum(0);den=np.maximum(n,1)
 def med(a):
  b=np.sort(np.where(a>0,a,np.inf),axis=0);n=(a>0).sum(0);m=np.take_along_axis(b,np.maximum((n-1)//2,0)[None],0)[0];return np.where(n>0,m,0)
 m3=med(D[:3]);m5=med(D);mx=D.max(0);mn=np.min(np.where(valid,D,np.inf),0);spread=np.where(n>0,mx-np.where(np.isfinite(mn),mn,0),0)
 cf=(C*valid).sum(0)/den;age=(valid*ages[:,None,None]).sum(0)/den;w=np.where(valid,(C+1)/np.maximum(D,.1)**2,0);w5=(D*w).sum(0)/np.maximum(w.sum(0),1e-12);agree=(valid&(abs(D-m5)<=.1)).sum(0)/den
 return np.stack([D[0],m3,m5,w5,n,cf,spread,age,agree],axis=-1).astype(np.float32)
class PhysicalMemory:
 def __init__(self,recording_id,model=None,history_period_s=.6):
  self.state=WorldState(recording_id);self.model=model or DepthModel();self.ring=[];self.history_period_s=history_period_s;self.last_update=None;self.last_t=None;self.voxels={}
 def step(self,t,z,c,K,pose,pose_time,hashes,update=None):
  z=np.asarray(z,np.float32);c=np.asarray(c,np.float32);R,T=map(np.asarray,pose)
  if z.shape!=(192,256) or c.shape!=z.shape or not np.isfinite(z).all() or (z<0).any() or not np.isin(c,[0,1,2]).all():raise ValueError('frozen learned model requires native 256x192 LiDAR metres and confidence 0/1/2')
  if R.shape!=(3,3) or T.shape!=(3,) or not np.isfinite(R).all() or not np.isfinite(T).all() or not np.allclose(R@R.T,np.eye(3),atol=1e-5) or np.linalg.det(R)<.999:raise ValueError('pose must be rigid world-to-camera')
  if len(K)!=4 or not np.isfinite(K).all() or min(K[:2])<=0 or not np.isfinite(t) or not np.isfinite(pose_time) or abs(pose_time-t)>.050001:raise ValueError('invalid calibration or timing')
  if self.last_t is not None and t<=self.last_t:raise ValueError('nonmonotonic sensor time')
  if len(hashes)<2 or any(len(h)!=64 for h in hashes):raise ValueError('required source hashes')
  self.ring=[e for e in self.ring if t-e[2]<=4.0]
  if self.ring:
   w=np.stack([warp(P,C,K,(R,T)) for P,C,ht,hp in self.ring]);ages=np.array([t-ht for P,C,ht,hp in self.ring],np.float32);s=summaries(w,ages);Ra,Ta=self.ring[0][3];delta=float(np.linalg.norm((-T@R)-(-Ta@Ra)))
  else:s=np.zeros((96,128,9),np.float32);delta=0.
  x=np.concatenate([z[::2,::2,None],c[::2,::2,None],s,np.full((96,128,1),abs(t-pose_time)*1000,np.float32),np.full((96,128,1),delta,np.float32)],axis=-1)
  p=self.model.predict(x);direct=z[::2,::2];historical=x[...,4].copy();learned=(direct>0)&(historical>0)
  if update is None:update=self.last_update is None or t-self.last_update>=self.history_period_s-1e-7
  if update:
   P,C=unproject(z,c,K,(R,T));self.ring.insert(0,(P,C,t,(R.copy(),T.copy())));self.ring=self.ring[:5];self.last_update=t
   # Store actual depth-sensor-derived points only, not learned predictions.
   if len(P):
    keys=np.floor(P/.05).astype(np.int64);uni,inv=np.unique(keys,axis=0,return_inverse=True);n=np.bincount(inv)
    sums=np.stack([np.bincount(inv,weights=P[:,j]) for j in range(3)],axis=1)
    for key,ps,count in zip(uni,sums,n):
     k=tuple(key);v=self.voxels.get(k)
     if v is None:self.voxels[k]=[ps/count,1]
     else:v[0]+=ps/count;v[1]+=1
  self.last_t=t;summary=dict(current_valid=int((direct>0).sum()),learned_fused=int(learned.sum()),historical_only=int(((direct<=0)&(historical>0)).sum()),unknown=int((p<=0).sum()),history_count=len(self.ring),history_updated=bool(update),model_seed=self.model.seed,model_params=self.model.params,depth_units='metres',output_shape=list(p.shape),source_hashes=list(hashes),pose_timestamp_s=pose_time,available_timestamp_s=max(t,pose_time),map_voxels=len(self.voxels),coordinate_frame='camera-relative; known estimated world-to-camera pose',kind='estimated')
  frame=self.state.step(float(t),[],scene_update={'history':self.ring,'last_depth':p,'historical_depth':historical,'surface_voxels':self.voxels},scene_summary=summary)
  return p,historical,x,frame
