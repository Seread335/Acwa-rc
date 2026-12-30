"""Native ARKitScenes RGB-D sensor adapter. Reads publisher depth/confidence PNGs and pose/K."""
import io,hashlib,zipfile,pathlib,json,time
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from .memory import PhysicalMemory
def digest(b):return hashlib.sha256(b).hexdigest()
def files(z,suffix):
 return {pathlib.PurePosixPath(n).stem.rsplit('_',1)[-1]:n for n in z.namelist() if n.endswith(suffix)}
def run(raw,out,recording_id,limit=None,schema=None,stride=2,seed=11):
 from .depth_model import DepthModel
 raw=pathlib.Path(raw);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
 tr=(raw/'lowres_wide.traj').read_bytes();arr=np.loadtxt(io.BytesIO(tr));rot=Rotation.from_rotvec(arr[:,1:4]).as_matrix();trans=arr[:,4:7]
 if not np.all(np.diff(arr[:,0])>0):raise ValueError('pose timestamps not increasing')
 state=PhysicalMemory(recording_id,DepthModel(seed=seed));start=time.perf_counter();frame_records=[];outputs=[];history=[];ts=[]
 with zipfile.ZipFile(raw/'lowres_depth.zip') as d,zipfile.ZipFile(raw/'confidence.zip') as c,zipfile.ZipFile(raw/'lowres_wide_intrinsics.zip') as k:
  ds,cs,ks=files(d,'.png'),files(c,'.png'),files(k,'.pincam');available=sorted(set(ds)&set(cs)&set(ks),key=float)
  if schema:
   rows=json.load(open(schema))['query'];wanted={r['t']:r for r in rows};updates={f'{t:.3f}' for r in rows for t in r['retained_times']}
   if not set(wanted)|updates <=set(available):raise ValueError('schema reference to absent sensor frame')
   items=sorted(set(wanted)|updates,key=float)
  else:wanted=None;updates=None;items=available[::stride]
  if limit is not None:items=items[:limit]
  for key in items:
   t=float(key);idx=int(np.argmin(np.abs(arr[:,0]-t)));pt=float(arr[idx,0])
   if abs(pt-t)>.050001:continue
   db=d.read(ds[key]);cb=c.read(cs[key]);kb=k.read(ks[key]);z=np.array(Image.open(io.BytesIO(db)),np.float32)/1000.;cf=np.array(Image.open(io.BytesIO(cb)),np.float32);whfx=tuple(map(float,kb.split()));assert whfx[:2]==(256,192);K=whfx[2:]
   p,h,x,rec=state.step(t,z,cf,K,(rot[idx],trans[idx]),pt,(digest(db),digest(cb),digest(kb),digest(tr)),update=None if updates is None else key in updates)
   if wanted is None or key in wanted:
    rec['scene']['actual_input_frame']=key;rec['scene']['history_times']=[r[2] for r in state.ring];frame_records.append(rec);outputs.append(p);history.append(h);ts.append(t)
 if not outputs:raise ValueError('no actual usable frames')
 np.savez_compressed(out/'depth_output.npz',timestamp_s=np.array(ts),depth_m=np.stack(outputs),historical_prediction_m=np.stack(history))
 xyz=np.array([v[0]/v[1] for v in state.voxels.values()],np.float32).reshape(-1,3);support=np.array([v[1] for v in state.voxels.values()],np.int32)
 np.savez_compressed(out/'world_map.npz',xyz_m=xyz,distinct_frame_support=support)
 with (out/'frames.jsonl').open('w') as f:
  for r in frame_records:f.write(json.dumps(r)+'\n')
 summary=dict(recording_id=recording_id,actual_frames=len(outputs),input_native_shape=[192,256],output_shape=list(outputs[0].shape),model_params=state.model.params,seed=seed,map_voxels=len(xyz),revisited_voxels=int((support>1).sum()),wall_s=time.perf_counter()-start,total_current_valid=sum(r['scene']['current_valid'] for r in frame_records),total_learned_fused=sum(r['scene']['learned_fused'] for r in frame_records),total_unknown=sum(r['scene']['unknown'] for r in frame_records),scope='actual native physical LiDAR and known estimated pose; no RGB or audio in this adapter; no reference labels read')
 (out/'summary.json').write_text(json.dumps(summary,indent=2));return summary
