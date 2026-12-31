"""Select actual timestamp-nearest frames from each 2s window in one video decode."""
import numpy as np,av,math
def decode_one(path):
    raw=[];tl=[];n=0;sr=0
    with av.open(str(path)) as c:
        if not c.streams.audio:raise ValueError('Actual audio required')
        for f in c.decode(audio=0):
            assert f.pts is not None
            a=f.to_ndarray();x=a.T if f.format.is_planar else a.reshape(-1,len(f.layout.channels))
            assert len(x)==f.samples
            if raw:assert x.dtype==raw[0].dtype and x.shape[1]==raw[0].shape[1] and sr==f.sample_rate
            sr=f.sample_rate;tl.append([n,n+len(x),float(f.pts*f.time_base)]);n+=len(x);raw.append(x.copy())
    if not raw:raise ValueError('Actual audio required')
    raw=np.concatenate(raw);tl=np.array(tl,np.float64)
    p=[];picked={};origin=None;cur=None;best=None;slots=None
    def finish():
        if cur is not None and all(x is not None for x in slots):
            ix=[x[0] for x in slots]
            if len(set(ix))==8 and np.all(np.diff(ix)>0):
                picked[cur]=(np.array(ix),np.stack([x[1].to_ndarray(format='rgb24') for x in slots]))
    with av.open(str(path)) as c:
        for j,v in enumerate(c.decode(video=0)):
            t_abs=float(v.pts*v.time_base)
            if origin is None:
                origin=min(t_abs,tl[0,2])
            if p and t_abs<=p[-1]:raise ValueError('Nonmonotone video PTS')
            p.append(t_abs);t=t_abs-origin;k=math.floor(t/2)
            if k != cur:
                finish();cur=k;best=np.full(8,np.inf);slots=[None]*8
            ds=np.abs(t-(2*k+(np.arange(8)+.5)/4))
            for i in np.flatnonzero(ds<best):
                best[i]=ds[i];slots[i]=(j,v)
        finish()
    if not p:raise ValueError('Actual video required')
    p=np.array(p,np.float64);p-=origin;tl[:,2]-=origin
    return p,raw,tl,sr,float(origin),picked
