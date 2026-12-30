"""Exact-output Aria geometry optimization candidates.
Calibration math based on Meta Project Aria Tools 2.4.1 (Apache-2.0):
https://github.com/facebookresearch/projectaria_tools/tree/e13fb966a443a7465b6fc0f68f7169bc0187a0b8
core/calibration/utility/Distort.cpp, core/image/utility/Distort.cpp, core/image/Image.h.
Only actual sensor arrays are sampled; no generated observation or color image.
"""
import hashlib,time
import numpy as np
from .scene_core import tf,proj
def hash_array(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a))).hexdigest()
class StereoMatcherCache:
    def __init__(self,shape=(384,384)):
        import cv2
        nd=128;par=dict(numDisparities=nd,blockSize=5,P1=200,P2=800,disp12MaxDiff=1,preFilterCap=31,uniquenessRatio=10,speckleWindowSize=50,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        self.left=cv2.StereoSGBM_create(minDisparity=0,**par);self.right=cv2.StereoSGBM_create(minDisparity=-nd,**par)
        self.yy,self.xx=np.indices(shape);self.shape=shape;self.nd=nd
    def depth(self,l,r,f,b):
        if l.shape!=self.shape or r.shape!=self.shape:raise ValueError('unexpected stereo dimensions')
        dl=self.left.compute(l,r);dr=self.right.compute(r,l);nd=self.nd;yy,xx=self.yy,self.xx
        fl=dl.astype(np.float32)/16.;fr=dr.astype(np.float32)/16.;xr=np.rint(xx-fl).astype(np.int32);inside=(xr>=0)&(xr<l.shape[1]);xs=np.clip(xr,0,l.shape[1]-1);rr=dr[yy,xs]
        valid=(dl>-16)&(fl>0)&inside&(rr>-(nd+1)*16)&(rr<0)&(np.abs(fl+fr[yy,xs])<=1)
        z=np.full(l.shape,np.nan,np.float32);z[valid]=f*b/fl[valid];valid&=(z>=.25)&(z<=10.);z[~valid]=np.nan
        return z
def projections(history,T,K,shape):
    fx,cx,cy=K;out=[];inv=np.linalg.inv(T)
    for p in history:
        q=tf(inv,p);i,u,v=proj(q,fx,fx,cx,cy,shape[1],shape[0]);z=np.full(np.prod(shape),np.inf,np.float32)
        np.minimum.at(z,v*shape[1]+u,q[i,2].astype(np.float32));z[~np.isfinite(z)]=np.nan;out.append(z.reshape(shape))
    return out
def lower_sort_old(out):
    a=np.stack(out);n=np.isfinite(a).sum(0);s=np.sort(np.where(np.isfinite(a),a,np.inf),axis=0);m=np.take_along_axis(s,np.maximum((n-1)//2,0)[None],axis=0)[0];m[~np.isfinite(m)]=np.nan;return m
def lower_sort_contiguous(out):
    a=np.stack(out,axis=-1);n=np.isfinite(a).sum(-1);s=np.sort(np.where(np.isfinite(a),a,np.inf),axis=-1);m=np.take_along_axis(s,np.maximum((n-1)//2,0)[...,None],axis=-1)[...,0];m[~np.isfinite(m)]=np.nan;return m
def lower_partition(out):
    a=np.stack(out,axis=-1);valid=np.isfinite(a);n=valid.sum(-1);kths=tuple(range((len(out)-1)//2+1));s=np.partition(np.where(valid,a,np.inf),kths,axis=-1);m=np.take_along_axis(s,np.maximum((n-1)//2,0)[...,None],axis=-1)[...,0];m[~np.isfinite(m)]=np.nan;return m
def lower_network(out):
    # Up to five values. Only finite lower ranks 1/2/3 are necessary.
    if not 1<=len(out)<=5:raise ValueError('network is limited to 1-5 actual history frames')
    v=[np.where(np.isfinite(x),x,np.inf) for x in out]
    n=sum(np.isfinite(x).astype(np.uint8) for x in v)
    if len(v)==1:return out[0]
    # Sort five input arrays via fixed compare/swap network; missing arrays inf.
    while len(v)<5:v.append(np.full_like(v[0],np.inf))
    for i,j in ((0,1),(3,4),(2,4),(2,3),(1,4),(0,3),(0,2),(1,3),(1,2)):
        lo=np.minimum(v[i],v[j]);hi=np.maximum(v[i],v[j]);v[i],v[j]=lo,hi
    m=np.where(n>=5,v[2],np.where(n>=3,v[1],v[0]));m[~np.isfinite(m)]=np.nan;return m
MEDIANS={'sort_old':lower_sort_old,'sort_contiguous':lower_sort_contiguous,'partition':lower_partition,'network':lower_network}
def history_prior(history,T,K,shape,method='partition',audit=None):
    if not history:return np.full(shape,np.nan,np.float32)
    p=projections(history,T,K,shape)
    if audit is None:return MEDIANS[method](p)
    ref=None
    # Rotate order per actual frame to avoid ordering bias.
    names=list(MEDIANS);off=audit['frames']%len(names);names=names[off:]+names[:off];results={}
    for n in names:
        t=time.perf_counter();a=MEDIANS[n](p);audit['seconds'][n]+=time.perf_counter()-t;results[n]=a
    ref=results['sort_old']
    for n,a in results.items():
        if ref.tobytes()!=a.tobytes():raise AssertionError('actual projected median mismatch '+n)
    audit['frames']+=1
    return results[method]
class SparseRGB:
    """Cache real camera-calibration inverse-warp coordinates on demand.
    Bilinear arithmetic explicitly follows uint8 RGB Eigen branch of the
    public SDK. An audit compares against its original full actual image.
    """
    def __init__(self,dst,src,width=640,height=480):
        self.dst=dst;self.src=src;self.width=width;self.height=height
        self.known=np.zeros(width*height,bool);self.xy=np.full((width*height,2),np.nan,np.float32)
        self.cache_seconds=0.;self.sample_seconds=0.;self.samples=0;self.misses=0
    def sample(self,raw,u,v):
        t=time.perf_counter();ids=v*self.width+u;new=np.unique(ids[~self.known[ids]])
        for i in new:
            x=int(i%self.width);y=int(i//self.width)
            ray=self.dst.unproject_no_checks(np.array([x,y],np.float64))
            point=self.src.project(ray)
            if point is not None:self.xy[i]=np.asarray(point,np.float32).reshape(2)
        self.known[new]=True;self.misses+=len(new);self.cache_seconds+=time.perf_counter()-t
        t=time.perf_counter();coords=self.xy[ids];x,y=coords.T
        h,w=raw.shape[:2]
        valid=np.isfinite(x)&np.isfinite(y)&(x>=0)&(y>=0)&(x<w-1)&(y<h-1)
        # At an exact last pixel coordinate C++ may read a neighbour with zero weight.
        # The ordinary reference is used if a calibration actually hits such an edge.
        valid_edge=np.isfinite(x)&np.isfinite(y)&(x>=0)&(y>=0)&(x<=w-1)&(y<=h-1)&~valid
        if valid_edge.any():raise ValueError('exact source image edge, sparse sampler unsupported')
        result=np.zeros((len(u),3),np.uint8)
        xi=x[valid].astype(np.int32);yi=y[valid].astype(np.int32)
        dx=(x[valid]-xi.astype(np.float32))[:,None];dy=(y[valid]-yi.astype(np.float32))[:,None];dxy=dx*dy
        a=raw[yi+1,xi+1].astype(np.float32)*dxy
        b=raw[yi+1,xi].astype(np.float32)*(dy-dxy)
        c=raw[yi,xi+1].astype(np.float32)*(dx-dxy)
        d=raw[yi,xi].astype(np.float32)*(np.float32(1)-dx-dy+dxy)
        result[valid]=(a+b+c+d).astype(np.uint8)
        self.samples+=len(u);self.sample_seconds+=time.perf_counter()-t
        return result
