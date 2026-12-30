"""Frozen learned gate for calibrated *rectified* native stereo disparity. No target access."""
from pathlib import Path
import numpy as np
FEATURES=('current_px','prior_px','last_px','residual_px','support_fraction','spread_px','mean_age_s','current_photo','prior_photo','texture','camera_motion_m','u_norm','v_norm')
SCALE=np.array([32,32,32,8,1,8,1,32,32,32,.25,1,1],np.float32)
SEEDS=(11,23,47,71,89)
def features_normalized(x):return np.clip(x.astype(np.float32)/SCALE,-10,10)
class StereoModel:
 def __init__(self,seed=11,path=None):
  self.seed=seed;self.path=Path(path or Path(__file__).parent/'models/stereo_gate.npz')
  with np.load(self.path,allow_pickle=False) as f:
   if tuple(f['features'])!=FEATURES or not np.array_equal(f['scale'],SCALE):raise ValueError('stereo feature schema mismatch')
   self.W,self.b,self.V,self.c=[f[f'{k}_{seed}'].copy() for k in ('W','b','V','c')]
  self.params=sum(a.size for a in (self.W,self.b,self.V,self.c))
 def alpha(self,x):
  h=np.maximum(features_normalized(x)@self.W+self.b,0)
  return (1/(1+np.exp(-np.clip(h@self.V+self.c,-30,30)))).reshape(x.shape[:-1])
 def predict(self,x):
  q=x[...,0].copy();s=(q>0)&(x[...,1]>0)
  q[s]+=self.alpha(x[s])*(x[...,1][s]-q[s]);return q
