"""Metric output from calibrated stereo estimates, not scanner truth.
Exports a current-only multi-frame map and a separate last-frame inferred cloud.
"""
from pathlib import Path
from contextlib import contextmanager
import json,zipfile,tempfile,os,math,time,hashlib,base64
import numpy as np
import cv2
from .stereo import unproject,digest
from .scene_core import voxel_update
from .runtime import peak_kib

def validate_calibration(K,R,T,baseline_m):
    if (K.shape!=(3,3) or R.shape!=(3,3) or T.shape!=(3,) or
        not np.all(np.isfinite(K)) or not np.all(np.isfinite(R)) or not np.all(np.isfinite(T)) or
        not math.isfinite(baseline_m) or min(K[0,0],K[1,1],baseline_m)<=0 or
        not np.allclose(K[2,:],[0,0,1],atol=1e-10) or abs(K[0,1])>1e-10 or abs(K[1,0])>1e-10 or
        not np.allclose(R@R.T,np.eye(3),atol=1e-4) or np.linalg.det(R)<.999):
        raise ValueError('invalid rectified pinhole calibration or pose')

def metric_depth(disparity,K,baseline_m):
    """Camera z-depth in metres; zero disparity is unknown -> NaN."""
    d=np.asarray(disparity)
    if d.ndim!=2 or not np.issubdtype(d.dtype,np.floating) or not np.isfinite(d).all() or (d<0).any():
        raise ValueError('invalid disparity plane')
    z=np.full(d.shape,np.nan,np.float32)
    np.divide(float(K[0,0])*float(baseline_m),d,out=z,where=d>0)
    if not np.isfinite(z[d>0]).all() or (z[d>0]<=0).any():raise ValueError('nonfinite metric depth')
    return z

def cloud(disparity,left,K,R,T,baseline_m,stride=1):
    """Measured grayscale samples, estimated geometric points, native (u,v)."""
    K,R,T=map(lambda x:np.asarray(x,dtype=np.float64),(K,R,T))
    validate_calibration(K,R,T,baseline_m);d=np.asarray(disparity)
    if left.shape!=d.shape or left.dtype!=np.uint8 or d.ndim!=2 or stride<1:raise ValueError('invalid native frame or stride')
    z=metric_depth(d,K,baseline_m)
    valid=np.isfinite(z)
    if stride>1:
        valid &= (np.arange(d.shape[0])[:,None]%stride==0)&(np.arange(d.shape[1])[None,:]%stride==0)
    v,u=np.nonzero(valid)
    # Same exact float32 geometry and convention as core history.
    sampled=np.where(valid,d,0).astype(np.float32)
    xyz=unproject(sampled,K,R,T,float(K[0,0])*float(baseline_m))
    colors=np.repeat(left[v,u,None],3,axis=1)
    assert len(xyz)==len(v)
    return xyz,colors,np.column_stack((u,v)).astype(np.int32),z[v,u]

def read_plane(f,shape):
    n=int(np.prod(shape))*4;b=f.read(n)
    if len(b)!=n:raise ValueError('truncated disparity source')
    return np.frombuffer(b,dtype='<f4').reshape(shape)

@contextmanager
def planes(path,keys):
    # Read one native plane at a time; no full archive array retained.
    from contextlib import ExitStack
    with zipfile.ZipFile(path) as z, ExitStack() as stack:
        handles=[];shapes=[]
        for k in keys:
            f=stack.enter_context(z.open(k+'.npy'));version=np.lib.format.read_magic(f)
            if version==(1,0):shape,fortran,dt=np.lib.format.read_array_header_1_0(f)
            elif version==(2,0):shape,fortran,dt=np.lib.format.read_array_header_2_0(f)
            else:raise ValueError('unsupported NPY version')
            if len(shape)!=3 or fortran or dt!=np.dtype('<f4'):raise ValueError('unexpected disparity archive schema')
            handles.append(f);shapes.append(shape)
        if len(set(shapes))!=1:raise ValueError('inconsistent disparity array shape')
        yield shapes[0],handles
        if any(f.read(1) for f in handles):raise ValueError('unexpected trailing disparity bytes')

def write_ply(path,xyz,rgb,support=None):
    xyz=np.asarray(xyz,dtype='<f4');rgb=np.asarray(rgb,dtype=np.uint8)
    if xyz.ndim!=2 or xyz.shape[1]!=3 or rgb.shape!=xyz.shape or not np.isfinite(xyz).all():raise ValueError('invalid point cloud')
    fields=[('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')]
    if support is not None:fields.append(('support','<u4'))
    a=np.empty(len(xyz),dtype=fields)
    for i,k in enumerate(('x','y','z')):a[k]=xyz[:,i]
    for i,k in enumerate(('red','green','blue')):a[k]=rgb[:,i]
    if support is not None:
        support=np.asarray(support)
        if support.shape!=(len(xyz),) or (support<1).any():raise ValueError('invalid support')
        a['support']=support
    header=('ply\nformat binary_little_endian 1.0\ncomment ACWA stereo estimate, coordinates in metres; not lidar truth\n'
            f'element vertex {len(a)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n'
            +('property uint support\n' if support is not None else '')+'end_header\n')
    with Path(path).open('wb') as f:f.write(header.encode('ascii'));f.write(a.tobytes())

def export(manifest,root,stereo,out,stride=4):
    if stride<1:raise ValueError('stride must be positive')
    root,stereo,out=map(Path,(root,stereo,out));out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError('choose a new cloud output directory')
    start=time.perf_counter();cpu=time.process_time()
    rows=json.loads(Path(manifest).read_text())['rows'];ms=digest(manifest)
    state=json.loads((stereo/'world-state.json').read_text())
    run=json.loads((stereo/'runtime.json').read_text())
    if run.get('manifest_sha256')!=ms:raise ValueError('output was not bound to this calibration manifest; rerun RC11 stereo --stream')
    n=run['frames'];rows=rows[:n]
    if len(rows)!=n or len(state)!=n or n<1:raise ValueError('manifest/output length mismatch')
    src=stereo/'stereo.npz';array_sha=digest(src);source_state_sha=digest(stereo/'world-state.json')
    if array_sha!=run.get('stereo_file_sha256') or source_state_sha!=run.get('state_file_sha256'):raise ValueError('stereo result integrity mismatch; rerun RC11 stereo --stream')
    voxel={};counts=[];frame_meta=[];histkeys=('current_disparity','estimated_disparity','historical_disparity')
    with tempfile.TemporaryDirectory(prefix='.acwa-cloud-',dir=out.parent) as td:
        publish=Path(td)/'result';publish.mkdir()
        with planes(src,histkeys) as (shape,handles):
            if shape[0]!=n:raise ValueError('archive/state length mismatch')
            for i,row in enumerate(rows):
                files=[root/row[k] for k in ('left','right')];hashes=[digest(p) for p in files]
                scene=state[i]['scene']
                if hashes!=row['sha256'] or hashes!=scene['source_hashes'] or float(row['timestamp_s'])!=state[i]['timestamp_s']:
                    raise ValueError('native input or timestamp mismatch')
                left=cv2.imdecode(np.frombuffer(files[0].read_bytes(),np.uint8),cv2.IMREAD_GRAYSCALE)
                if left is None or left.shape!=shape[1:]:raise ValueError('native frame shape mismatch')
                K,R,T=map(np.asarray,(row['K'],row['R'],row['T']));b=float(row['baseline_m']);validate_calibration(K,R,T,b)
                current,estimated,historical=[read_plane(f,shape[1:]) for f in handles]
                if np.count_nonzero(current>0)!=scene['current_valid'] or np.count_nonzero(historical>0)!=scene['prior_valid'] or np.count_nonzero(estimated<=0)!=scene['unknown']:
                    raise ValueError('state/disparity validity count mismatch')
                xyz,rgb,uv,z=cloud(current,left,K,R,T,b,stride)
                voxel_update(voxel,xyz,rgb.astype(np.float64));counts.append(len(xyz))
                frame_meta.append(dict(frame=i,timestamp_s=row['timestamp_s'],source_hashes=hashes,pose_R_world_to_camera=R.tolist(),pose_T_world_to_camera_m=T.tolist(),intrinsics=K.tolist(),baseline_m=b,current_sampled_points=len(xyz)))
                if i==n-1:
                    qxyz,qrgb,quv,qz=cloud(estimated,left,K,R,T,b,stride)
                    # Estimated output is labelled and never inserted into evidence map.
                    write_ply(publish/'last-current.ply',xyz,rgb)
                    write_ply(publish/'last-estimated.ply',qxyz,qrgb)
                    np.savez_compressed(publish/'last-depth-m.npz',current_depth_m=metric_depth(current,K,b),estimated_depth_m=metric_depth(estimated,K,b),historical_depth_m=metric_depth(historical,K,b),current_pixel_uv=uv,current_xyz_m=xyz,current_gray=rgb[:,0],estimated_pixel_uv=quv,estimated_xyz_m=qxyz,estimated_gray=qrgb[:,0])
        if not voxel:raise ValueError('no current stereo observations')
        # Sorted indices make export deterministic. Support is number of frames with >=1 current sample.
        keys=np.asarray(sorted(voxel),np.int32);vals=[voxel[tuple(k)] for k in keys.tolist()]
        xyz=np.asarray([v[0]/v[2] for v in vals],np.float32)
        rgb=np.asarray([np.clip(np.rint(v[1]/v[2]),0,255) for v in vals],np.uint8);support=np.asarray([v[2] for v in vals],np.int32)
        write_ply(publish/'world-current.ply',xyz,rgb,support)
        np.savez_compressed(publish/'world-current.npz',xyz_m=xyz,rgb_observed=rgb,voxel_index=keys,frame_support=support)
        meta=dict(scope='current-only stereo-estimated surface geometry, not lidar ground truth; no object identity; static-map assumption may smear moving objects; support counts frame observations, not calibrated confidence',
                  units='metres; current, historical and fused depth are estimates, NaN unknown',coordinate_frame='supplied estimated world-to-camera calibration, OpenCV camera X right Y down Z forward; world coordinates use supplied R,T',
                  source_archive_sha256=array_sha,source_state_sha256=source_state_sha,manifest_sha256=ms,mode=run['policy'],weight_sha256=run.get('weight_sha256'),n_frames=n,native_image_shape=list(shape[1:]),grid_stride=stride,voxel_size_m=.05,current_input_points=sum(counts),point_count=len(xyz),revisited_voxels=int((support>1).sum()),last_current_points=len(uv),last_estimated_points=len(quv),frames=frame_meta)
        # Viewer displays the exact output points; never fills unknown space.
        from .cloud_viewer import render
        render(publish/'world-view.html',xyz,rgb,support,meta)
        meta.update(wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu,peak_kib=peak_kib())
        (publish/'cloud-report.json').write_text(json.dumps(meta,indent=2));os.replace(publish,out)
    return meta
