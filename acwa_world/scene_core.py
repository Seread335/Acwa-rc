"""Causal physical-scene geometry and native audio descriptors; no source localization."""
import numpy as np
def points(z,fx,cx,cy,step=1):
 valid=np.isfinite(z)&(z>0)
 if step>1:
  yy,xx=np.indices(z.shape);valid&=(xx%step==0)&(yy%step==0)
 yy,xx=np.where(valid);p=z[yy,xx];return np.stack([(xx-cx)*p/fx,(yy-cy)*p/fx,p],axis=1),yy,xx
def tf(T,p):return p@T[:3,:3].T+T[:3,3]
def proj(P3,fx,fy,cx,cy,w,h):
 z=P3[:,2];good=(z>0.1)&np.all(np.isfinite(P3),axis=1);idx=np.where(good)[0];q=P3[idx];u=np.rint(fx*q[:,0]/q[:,2]+cx).astype(int);v=np.rint(fy*q[:,1]/q[:,2]+cy).astype(int);inside=(u>=0)&(u<w)&(v>=0)&(v<h);return idx[inside],u[inside],v[inside]
def anchor(points_world,points_rgb,uu,vv,box):
 x0,y0,x1,y1=box;dx=.2*(x1-x0);dy=.2*(y1-y0)
 ix=np.where((uu>=x0+dx)&(uu<=x1-dx)&(vv>=y0+dy)&(vv<=y1-dy))[0]
 if len(ix)<20:return None
 z=points_rgb[ix,2];median=float(np.median(z));valid=abs(z-median)<=max(.15,.2*median);ix=ix[valid]
 if len(ix)<10:return None
 p=points_world[ix];cent=np.median(p,axis=0);mad=float(np.median(np.linalg.norm(p-cent,axis=1)));return {'surface_anchor_world_m':cent.tolist(),'central_box_inlier_count':int(len(ix)),'rgb_depth_median_m':median,'surface_anchor_mad_m':mad}
def voxel_update(vox,world,colors,return_grouping=False):
 keys=np.floor(world/.05).astype(np.int32);uni,inv=np.unique(keys,axis=0,return_inverse=True);count=np.bincount(inv,minlength=len(uni));sums=np.stack([np.bincount(inv,weights=world[:,c],minlength=len(uni)) for c in range(3)],1);csums=np.stack([np.bincount(inv,weights=colors[:,c],minlength=len(uni)) for c in range(3)],1)
 for k,psum,csum,n in zip(uni,sums,csums,count):
  key=tuple(k.tolist());pmean=psum/n;cmean=csum/n
  if key in vox:vox[key][0]+=pmean;vox[key][1]+=cmean;vox[key][2]+=1
  else:vox[key]=[pmean.copy(),cmean.copy(),1]
 if return_grouping:return uni,inv,count,sums,csums
def native_audio(pcm,previous_rms=None):
 w=pcm.astype(np.float32)/32768.;rms=np.sqrt(np.mean(w*w,axis=0));db=20*np.log10(np.maximum(rms,1e-12));peak=np.max(np.abs(pcm.astype(np.int32)),axis=0)
 return dict(rms_dbfs=db.tolist(),raw_peak=peak.tolist(),rms_change_db=None if previous_rms is None else (db-np.asarray(previous_rms)).tolist())
