"""One causal calibrated stereo session; bounded output memory with lossless NPZ."""
from .runtime import peak_kib
from pathlib import Path
from dataclasses import dataclass
import hashlib,json,time,tempfile,zipfile,os,math
import numpy as np,cv2
from .stereo_fast import FastStereoMemory
from .stereo import StereoMemory,digest
from .stereo_model import StereoModel

@dataclass(frozen=True)
class StereoResult:
    estimated: np.ndarray
    current: np.ndarray
    historical: np.ndarray
    state: dict

class StereoSession:
    """Use raw rectified uint8 images in timestamp order. Supply real SHA256 provenance.
    Returns disparity in pixels (0 unknown), not ground truth or object identities.
    Caller owns calibration/pose and should consume each result before requesting another.
    """
    def __init__(self,recording_id='calibrated-stereo',mode='fixed',seed=11):
        if mode not in ('current','fixed','forest','multisite'):raise ValueError('unknown stereo policy')
        self.mode=mode;self.shape=None;self.model=None
        if mode in ('current','fixed'):self.memory=FastStereoMemory(recording_id,mode)
        else:
            self.model=StereoModel(seed,Path(__file__).parent/'models'/('stereo_gate.npz' if mode=='forest' else 'stereo_multisite.npz'))
            self.memory=StereoMemory(recording_id,self.model)
    @property
    def model_params(self):return self.model.params if self.model else 0
    @property
    def weight_sha256(self):return digest(self.model.path) if self.model else None
    def step(self,t,left,right,K,R,T,baseline_m,source_hashes):
        if not math.isfinite(t) or self.memory.state.t is not None and t<=self.memory.state.t:raise ValueError('nonmonotonic time')
        if len(source_hashes)!=2 or any(not isinstance(h,str) or len(h)!=64 or any(c not in '0123456789abcdef' for c in h) for h in source_hashes):raise ValueError('two physical input SHA256 hashes required')
        if left.ndim!=2 or right.shape!=left.shape or left.dtype!=np.uint8 or right.dtype!=np.uint8:raise ValueError('rectified native uint8 pair required')
        if self.shape is not None and left.shape!=self.shape:raise ValueError('frame shape changed within session')
        if self.model is None:q,d,p,frame=self.memory.step(t,left,right,np.asarray(K),np.asarray(R),np.asarray(T),baseline_m,list(source_hashes))
        else:
            q,x,frame=self.memory.step(t,left,right,np.asarray(K),np.asarray(R),np.asarray(T),baseline_m,list(source_hashes))
            d=x[...,0].copy();p=x[...,1].copy()
        self.shape=left.shape;frame['scene']['policy']=self.mode
        return StereoResult(q,d,p,frame)

NAMES=('estimated_disparity','current_disparity','historical_disparity')
def run(manifest,root,out,seed=11,mode='fixed',limit=None,compression=1):
    manifest_sha256=digest(manifest);rows=json.loads(Path(manifest).read_text())['rows'][:limit]
    if not rows:raise ValueError('empty input')
    root=Path(root);out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):raise FileExistsError('stream output must be absent or empty')
    cv2.setNumThreads(2);session=StereoSession(mode=mode,seed=seed)
    start=time.perf_counter();cpu=time.process_time();decode=compute=serialize=0.;n=len(rows);staging_bytes=0
    # Keep partial result private until all frames and archive are complete.
    with tempfile.TemporaryDirectory(prefix='.acwa-stream-',dir=out.parent) as td:
        temp=Path(td);publish=temp/'result';publish.mkdir();files=[]
        from contextlib import ExitStack
        with ExitStack() as stack:
            js=stack.enter_context((publish/'world-state.json').open('w',encoding='utf8'));js.write('[\n')
            for i,row in enumerate(rows):
                t=time.perf_counter();paths=[root/row[key] for key in ('left','right')];hashes=[digest(p) for p in paths]
                if hashes!=row['sha256']:raise ValueError('source image hash mismatch')
                l,r=[cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),cv2.IMREAD_GRAYSCALE) for p in paths]
                if l is None or r is None:raise ValueError('failed to decode physical input')
                decode+=time.perf_counter()-t;t=time.perf_counter()
                result=session.step(float(row['timestamp_s']),l,r,*map(np.asarray,(row['K'],row['R'],row['T'])),float(row['baseline_m']),hashes)
                compute+=time.perf_counter()-t;t=time.perf_counter()
                if i==0:
                    for name in NAMES:
                        f=stack.enter_context((temp/(name+'.npy')).open('wb'));files.append(f)
                        np.lib.format.write_array_header_1_0(f,dict(descr=np.lib.format.dtype_to_descr(np.dtype('<f4')),fortran_order=False,shape=(n,*l.shape)))
                for f,a in zip(files,(result.estimated,result.current,result.historical)):
                    if a.shape!=session.shape or a.dtype!=np.float32:raise ValueError('unexpected output shape/dtype')
                    # Only a single contiguous native plane at once; never map the whole sequence.
                    f.write(memoryview(np.ascontiguousarray(a,dtype='<f4')).cast('B'))
                if i:js.write(',\n')
                js.write('\n'.join('  '+line for line in json.dumps(result.state,indent=2).splitlines()))
                serialize+=time.perf_counter()-t
            js.write('\n]')
        t=time.perf_counter()
        staging_bytes=sum((temp/(name+'.npy')).stat().st_size for name in NAMES)
        expected=n*int(np.prod(session.shape))*4
        for name in NAMES:
            with (temp/(name+'.npy')).open('rb') as f:
                assert np.lib.format.read_magic(f)==(1,0)
                sh,fo,dt=np.lib.format.read_array_header_1_0(f)
                assert sh==(n,*session.shape) and not fo and dt==np.dtype('<f4')
                if os.fstat(f.fileno()).st_size-f.tell()!=expected:raise OSError('incomplete output')
        with zipfile.ZipFile(publish/'stereo.npz','w',compression=zipfile.ZIP_DEFLATED,compresslevel=compression,allowZip64=True) as z:
            for name in NAMES:z.write(temp/(name+'.npy'),arcname=name+'.npy')
        serialize+=time.perf_counter()-t
        t=time.perf_counter();output_sha=digest(publish/'stereo.npz');state_sha=digest(publish/'world-state.json');integrity_s=time.perf_counter()-t
        report=dict(frames=n,wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu,peak_kib=peak_kib(),policy=mode,model_params=session.model_params,weight_sha256=session.weight_sha256,implementation='bounded_stream',manifest_sha256=manifest_sha256,stereo_file_sha256=output_sha,state_file_sha256=state_sha,output_integrity_s=integrity_s,compression_level=compression,decode_hash_s=decode,compute_s=compute,serialize_s=serialize,output_bytes=(publish/'stereo.npz').stat().st_size,temporary_uncompressed_npy_bytes=staging_bytes)
        (publish/'runtime.json').write_text(json.dumps(report,indent=2))
        # Atomic directory publication within same filesystem; do not overwrite existing results.
        if out.exists():out.rmdir()
        os.replace(publish,out)
    return report
