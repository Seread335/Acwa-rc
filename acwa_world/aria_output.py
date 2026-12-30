"""Bounded per-plane serialization, compatible with legacy NPZ output."""
from pathlib import Path
import zipfile,tempfile,os
import numpy as np
class AriaDepthOutput:
    def __init__(self,root,shape=(384,384)):
        self._dir=tempfile.TemporaryDirectory(prefix='.aria-depth-',dir=root)
        self.root=Path(self._dir.name);self.shape=shape;self.count=0
        self.files=[(self.root/k).open('wb') for k in ('depth.raw','prior.raw')]
    def append(self,z,p):
        for a,f in zip((z,p),self.files):
            if a.shape!=self.shape or a.dtype!=np.float32:raise ValueError('unexpected real depth shape/type')
            f.write(memoryview(np.ascontiguousarray(a,dtype='<f4')).cast('B'))
        self.count+=1
    def save(self,path,q,s):
        if self.count!=len(q) or self.count!=len(s) or not self.count:raise ValueError('mismatched depth frames')
        for f in self.files:f.close()
        bytes_=sum((self.root/k).stat().st_size for k in ('depth.raw','prior.raw'))
        if bytes_!=self.count*np.prod(self.shape)*8:raise ValueError('incomplete staged depth')
        with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
            for key,a in [('query_ns',q),('stereo_ns',s)]:
                with z.open(key+'.npy','w',force_zip64=True) as f:np.lib.format.write_array(f,np.asarray(a,dtype='<i8'),allow_pickle=False)
            for key,name in [('depth','depth.raw'),('historical_prediction_m','prior.raw')]:
                with z.open(key+'.npy','w',force_zip64=True) as f,(self.root/name).open('rb') as inp:
                    np.lib.format.write_array_header_1_0(f,dict(descr='<f4',fortran_order=False,shape=(self.count,*self.shape)))
                    while b:=inp.read(2**20):f.write(b)
        self.close()
        return bytes_
    def close(self):
        for f in self.files:f.close()
        self._dir.cleanup()
