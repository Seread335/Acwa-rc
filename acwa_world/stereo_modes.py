"""Explicit stereo policies. Default fixed arithmetic fusion is not a learned model."""
from .runtime import peak_kib
from pathlib import Path
import json,time
import numpy as np,cv2
from .stereo import StereoMemory,digest
from .stereo_model import StereoModel
class FixedMean:
 params=0
 def predict(self,x):
  d=x[...,0];p=x[...,1];return np.where((d>0)&(p>0),(d+p)/2,d)
def run(manifest,root,out,seed=11,mode='fixed',limit=None):
 if mode not in ('current','fixed','forest','multisite'):raise ValueError('unknown stereo policy')
 models=Path(__file__).parent/'models'
 model=None if mode=='current' else FixedMean() if mode=='fixed' else StereoModel(seed,models/('stereo_gate.npz' if mode=='forest' else 'stereo_multisite.npz'))
 rows=json.loads(Path(manifest).read_text())['rows'];root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(2);memory=StereoMemory('calibrated-stereo',model);start=time.perf_counter();cpu=time.process_time();qs=[];ds=[];ps=[];logs=[]
 for row in rows[:limit]:
  paths=[root/row[key] for key in ('left','right')];hashes=[digest(p) for p in paths]
  if hashes!=row['sha256']:raise ValueError('source image hash mismatch')
  l,r=[cv2.imread(str(p),cv2.IMREAD_GRAYSCALE) for p in paths]
  if l is None or r is None:raise ValueError('failed to decode physical input')
  q,x,frame=memory.step(float(row['timestamp_s']),l,r,*map(np.asarray,(row['K'],row['R'],row['T'])),float(row['baseline_m']),hashes)
  frame['scene']['policy']=mode
  qs.append(q);ds.append(x[...,0].copy());ps.append(x[...,1].copy());logs.append(frame)
 if not qs:raise ValueError('empty input')
 np.savez_compressed(out/'stereo.npz',estimated_disparity=np.stack(qs),current_disparity=np.stack(ds),historical_disparity=np.stack(ps))
 (out/'world-state.json').write_text(json.dumps(logs,indent=2))
 report=dict(frames=len(qs),wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu,peak_kib=peak_kib(),policy=mode,model_params=model.params if model else 0,weight_sha256=digest(model.path) if isinstance(model,StereoModel) else None)
 (out/'runtime.json').write_text(json.dumps(report,indent=2));return report
