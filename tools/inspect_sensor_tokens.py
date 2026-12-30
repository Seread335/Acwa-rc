"""Inspect actual exported numeric evidence; no semantic inference is performed."""
import argparse,json
from pathlib import Path
import numpy as np
from acwa_world.sensor_tokens import query_tokens
p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--query',type=int,default=0);args=p.parse_args()
meta=json.loads((args.directory/'sensor_tokens.json').read_text())
with np.load(args.directory/'sensor_tokens.npz',allow_pickle=False) as f:
    row=query_tokens(f,args.query)
a=row['audio_values'];m=row['audio_valid'];xyz=row['xyz_m']
print(json.dumps(dict(schema=meta['schema'],query=args.query,query_ns=int(row['frame'][0]),
 spatial_tokens=len(xyz),current_sampled_rays=int(row['sampled_ray_count'].sum()),revisited_current_voxels=int((row['distinct_frame_support']>1).sum()),
 audio_channels_with_valid_values=int(m.any(1).sum()),
 audio_rms_dbfs=[float(v) if ok else None for v,ok in zip(a[:,0],m[:,0])],
 xyz_min_m=xyz.min(0).tolist() if len(xyz) else None,xyz_max_m=xyz.max(0).tolist() if len(xyz) else None,
 note='Current stereo estimates and native microphone features only. Not semantic meaning or physical ground truth.'),indent=2))
