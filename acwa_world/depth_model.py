"""Frozen metric memory model from real-only 1.21.99. No target access at inference."""
from pathlib import Path
import numpy as np
FEATURES=('current','confidence','last','med3','med5','weighted5','support','mean_conf','spread','mean_age','agreement','abs_lag_ms','view_delta_m')
def modelx(x):
 d,c,l,m3,m,w,n,g,s,a,agree,lag,v=np.moveaxis(x,-1,0)
 return np.stack([d,m,m-d,c,np.log1p(n),g,s,a,np.where(l>0,l-d,0),l>0,lag/50,v,agree],axis=-1).astype(np.float32)
class DepthModel:
 def __init__(self,weights=None,seed=11):
  self.path=Path(weights or Path(__file__).resolve().parent/'models/depth_huber10.npz')
  with np.load(self.path,allow_pickle=False) as w:self.w={k:w[f'huber10_{seed}_{k}'].copy() for k in ('mu','sd','w1','b1','w2','b2')}
  self.seed=seed;self.params=sum(self.w[k].size for k in ('w1','b1','w2','b2'))
  if self.params!=481 or any(not np.isfinite(z).all() for z in self.w.values()) or (self.w['sd']<=0).any():raise ValueError('invalid frozen checkpoint')
 def predict(self,x,allow_history_only=False):
  x=np.asarray(x,np.float32)
  if x.shape[-1]!=13 or not np.isfinite(x).all():raise ValueError('expected 13 finite features')
  d=x[...,0];m=x[...,4];valid=(d>0)&(m>0);p=d.copy();w=self.w
  if allow_history_only:p=np.where(d>0,d,m)
  a=modelx(x)[valid];z=(a-w['mu'])/w['sd'];g=1/(1+np.exp(-np.clip(np.maximum(z@w['w1']+w['b1'],0)@w['w2']+w['b2'],-30,30))).ravel()
  p[valid]=d[valid]+(m[valid]-d[valid])*g
  # Bounded interpolation: model cannot hallucinate beyond both input-depth hypotheses.
  if not np.isfinite(p).all() or (p<0).any():raise ValueError('invalid output')
  return p
