"""Offline export of existing real numeric outputs. No model inference or external connections."""
import argparse,base64,hashlib,json,time
from pathlib import Path
import numpy as np
def sha(p):return hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
def pack(a,dtype):
 a=np.ascontiguousarray(a,dtype=np.dtype(dtype));raw=a.tobytes()
 return dict(shape=list(a.shape),dtype=dtype,sha256=hashlib.sha256(raw).hexdigest(),base64=base64.b64encode(raw).decode())
def export(aria,stereo,out):
 start=time.perf_counter();a=Path(aria);s=Path(stereo);out=Path(out)
 paths=[a/x for x in ('world_map.npz','depth_output.npz','summary.json','frames.jsonl')]+[s/x for x in ('stereo.npz','runtime.json','world-state.json','clean-manifest.json')]
 hashes={p.name:sha(p) for p in paths}
 m=np.load(paths[0],allow_pickle=False);d=np.load(paths[1],allow_pickle=False);summary=json.loads(paths[2].read_text());frames=[json.loads(l) for l in paths[3].read_text().splitlines()]
 xyz=m['xyz_m'];rgb=m['rgb_observed'];support=m['distinct_frame_support'];assert xyz.shape==(summary['map_voxels'],3) and xyz.shape==rgb.shape and support.shape==(len(xyz),) and np.isfinite(xyz).all() and (support>=1).all()
 assert int((support>1).sum())==summary['revisited_voxels']
 dep=d['depth'];hist=d['historical_prediction_m'];assert dep.shape==hist.shape and len(frames)==len(dep)==summary['actual_frames']
 assert np.array_equal(d['query_ns'],[f['scene']['query_ns'] for f in frames]) and np.array_equal(d['stereo_ns'],[f['scene']['stereo_capture_ns'] for f in frames])
 rows=[]
 for i,f in enumerate(frames):
  r=f['scene'];assert int(np.isfinite(dep[i]).sum())==r['current_depth_valid'] and int(np.isfinite(hist[i]).sum())==r['historical_depth_valid']
  assert not r['audio'] or r['audio']['last_ns']<=r['query_ns']
  rows.append(dict(t=f['timestamp_s'],query_ns=str(r['query_ns']),stereo_ns=str(r['stereo_capture_ns']),current=r['current_depth_valid'],prior=r['historical_depth_valid'],common=r['common_depth_count'],mae=r['prior_current_mae_m'],map_voxels=r['map_voxels'],rgb_index=r['rgb_frame_index'],stereo_index=r['stereo_pair_index'],hashes=r['source_hashes'],audio=r['audio']))
 assert sum(x['current'] for x in rows)==summary['stereo_current_valid'] and sum(x['audio'] is not None for x in rows)==summary['actual_audio_windows']
 q=np.load(paths[4],allow_pickle=False);runtime=json.loads(paths[5].read_text());states=json.loads(paths[6].read_text());manifest=json.loads(paths[7].read_text())['rows']
 st={k:q[k] for k in ('current_disparity','historical_disparity','estimated_disparity')};assert len(states)==len(manifest)==runtime['frames']==len(st['estimated_disparity'])
 sr=[]
 for i,(f,r) in enumerate(zip(states,manifest)):
  z=f['scene'];assert z['source_hashes']==r['sha256'] and f['timestamp_s']==r['timestamp_s'] and np.count_nonzero(st['current_disparity'][i]>0)==z['current_valid']
  assert np.array_equal(st['estimated_disparity'][i]>0,st['current_disparity'][i]>0)
  sr.append(dict(t=r['timestamp_s']-manifest[0]['timestamp_s'],source_t=r['timestamp_s'],current=z['current_valid'],prior=z['prior_valid'],fused=z['fused'],unknown=z['unknown'],source_hashes=z['source_hashes'],baseline_m=r['baseline_m'],focal_px=r['K'][0][0]))
 # Exact float samples of real output, deterministic stride chosen only for the display.
 data=dict(version='RC6',provenance=hashes,aria=dict(summary=summary,rows=rows,world=dict(xyz=pack(xyz,'<f4'),rgb=pack(rgb,'u1'),support=pack(support,'<i4'),center=np.median(xyz,axis=0).tolist(),span=float(np.max(np.quantile(xyz,.99,axis=0)-np.quantile(xyz,.01,axis=0)))),depth=pack(dep[:,::6,::6],'<f4'),prior=pack(hist[:,::6,::6],'<f4'),stride=6,native_shape=list(dep.shape)),stereo=dict(runtime=runtime,rows=sr,stride=8,native_shape=list(st['estimated_disparity'].shape),source_archive_sha256='926eef4413f7d9e983506546d6ccbe5f0b7d9f1c1ec251eaa5f7a28cc31fb608',weight_sha256='2c2a4729277b7acdf912d70cbe0062c8a6347f768cf104eb151c4ab9e9eac830',**{k:pack(v[:,::8,::8],'<f4') for k,v in st.items()}))
 template=Path(__file__).with_name('viewer_template.html').read_text();payload=json.dumps(data,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
 out.write_text(template.replace('/*__DATA__*/',payload),encoding='utf-8')
 audit=dict(status='PASS',output_sha256=sha(out),output_bytes=out.stat().st_size,aria_frames=len(rows),aria_audio_windows=summary['actual_audio_windows'],aria_map_points=len(xyz),aria_display_depth_values=int(dep[:,::6,::6].size+hist[:,::6,::6].size),stereo_frames=len(sr),stereo_display_values=int(sum(v[:,::8,::8].size for v in st.values())),source_output_hashes=hashes,wall_s=time.perf_counter()-start,description='All full counts and source timestamp associations checked; displayed arrays are exact little-endian copies at fixed strides; no added observations.')
 return audit
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--aria',required=True);p.add_argument('--stereo',required=True);p.add_argument('--out',required=True);a=p.parse_args();print(json.dumps(export(a.aria,a.stereo,a.out),indent=2))
