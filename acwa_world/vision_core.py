"""Frozen 1.21.5 semantic spatial primitive moved into main; no algorithm changes."""
import numpy as np,cv2
H,W=15,20;N=H*W
xy=np.stack(np.meshgrid(np.arange(W),np.arange(H)),axis=-1).reshape(N,2)
LOCAL=(abs(xy[:,None]-xy[None,:]).max(-1)<=12)
def xyzmask(dep,mask,K):
 y,x=np.nonzero(mask&(dep>=150)&(dep<=5000));z=dep[y,x].astype(float)/1000
 if not len(z):return np.zeros((0,3))
 return np.column_stack([(x-K[0,2])*z/K[0,0],(y-K[1,2])*z/K[1,1],z])
def prop(f,contexts,local=True):
    a=np.concatenate([(np.exp((f@v.T)/.1)*LOCAL if local else np.exp((f@v.T)/.1)).T for v in [z[0] for z in contexts]],axis=0)
    thresh=np.partition(a,-5,axis=0)[-5];a[a<thresh]=0
    a=a/np.maximum(a.sum(0),1e-12);return np.concatenate([z[1] for z in contexts])@a
def location(p,dep,K):
    mask=cv2.resize(p.reshape(H,W).astype(np.float32),(dep.shape[1],dep.shape[0]),interpolation=cv2.INTER_LINEAR)>=.5
    n,l,st,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
    if n<=1:return None,0
    i=1+np.argmax(st[1:,cv2.CC_STAT_AREA]);mask=l==i
    valid=mask&(dep>=150)&(dep<=5000)
    if valid.sum()<25:return None,0
    z=float(np.median(dep[valid]))/1000;valid&=abs(dep/1000-z)<=max(.08,.1*z)
    pts=xyzmask(dep,valid,K)
    if len(pts)<25:return None,0
    return np.median(pts,axis=0),float(mask.sum()*z*z/(K[0,0]*K[1,1]))
