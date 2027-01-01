"""Calibrated RGB-D observations in the existing lossless NativeEvidenceIndex.
Historical reprojection is estimated geometry, never measured target depth.
No learned model or target image is required for readout.
"""
import argparse, hashlib, json, pathlib, re, sys
import numpy as np
from PIL import Image
P=pathlib.Path(__file__).resolve().parent
sys.path[:0]=[str(P.parent),str(P.parent/'direct-av'/'native')]
from acwa_native.store import NativeTokenStore,digest
from acwa_native.index import NativeEvidenceIndex
from acwa_world.memory import unproject
from acwa_world.scene_core import proj

ENCODER='acwa/calibrated-rgbd/1'
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def rigid(pose):
    R,T=np.asarray(pose[0],np.float64),np.asarray(pose[1],np.float64)
    if R.shape!=(3,3) or T.shape!=(3,) or not np.isfinite(R).all() or not np.isfinite(T).all() or not np.allclose(R@R.T,np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(R),1,atol=1e-6):
        raise ValueError('invalid world-to-camera pose')
    return R,T
def calibration(K):
    K=np.asarray(K,np.float64)
    if K.shape!=(4,) or not np.isfinite(K).all() or min(K[:2])<=0:raise ValueError('invalid calibrated intrinsics')
    return K
def admit(root,source_sha,depth_path,rgb_path,depth_s,rgb_s,pose_s,K,pose,depth_factor,clock,frame):
    """Add one actual measured observation. source_sha identifies the original recording.
    The caller supplies its calibrated coordinate frame and timestamps, not guessed metadata.
    """
    root=pathlib.Path(root);root.mkdir(parents=True,exist_ok=True);K=calibration(K);R,T=rigid(pose)
    ts=np.array([depth_s,rgb_s,pose_s],np.float64)
    if not re.fullmatch(r'[0-9a-f]{64}',source_sha) or not clock or not frame or not np.isfinite(ts).all() or pose_s>depth_s or depth_factor<=0 or not np.isfinite(depth_factor):raise ValueError('invalid source metadata')
    with Image.open(depth_path) as im:
        if im.format!='PNG' or im.mode not in ('I;16','I;16B','I;16L','I'):raise ValueError('expected native 16-bit depth PNG')
        d=np.array(im)
    with Image.open(rgb_path) as im:
        if im.format!='PNG' or im.mode!='RGB':raise ValueError('expected native RGB image')
        rgb=np.array(im)
    if d.ndim!=2 or d.dtype.kind not in 'ui' or d.min()<0 or d.max()>65535 or rgb.shape!=d.shape+(3,):raise ValueError('expected registered uint16 depth and RGB')
    d=d.astype(np.uint16,copy=False)
    if not np.any(d):raise ValueError('no measured depth')
    z=d.astype(np.float64)/depth_factor
    points,colors=unproject(z,rgb,K,(R,T))
    # One row per physical observation, not one timestamp invented per point.
    arrays={'depth_u16':d[None], 'rgb_u8':rgb[None], 'world_points_m':points[None],
            'point_rgb':colors[None],'intrinsics':K[None],'rotation_world_to_camera':R[None],
            'translation_world_to_camera_m':T[None],'sensor_times_s':ts[None]}
    hashes={'depth_png':digest(depth_path),'rgb_png':digest(rgb_path)}
    meta=dict(source_sha256=source_sha,encoder_id=ENCODER,clock=clock,frame=frame,depth_factor=float(depth_factor),
              timestamps_s=ts.tolist(),available_after_s=float(ts.max()),source_image_sha256=hashes,
              kind='measured sensor depth; world points derived using supplied calibration and pose')
    index=NativeEvidenceIndex(root/'evidence')
    # staging removed after verified immutable copy; original PNG is not copied to native cache.
    import tempfile
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        NativeTokenStore(tmp).write(arrays,meta)
        key=index.register(tmp,modality='spatial',tensor_key='world_points_m',native_dtype='float64 metres',spans=[[depth_s,depth_s]],available_after_s=float(ts.max()),time_mapping='physical depth instant; RGB/pose availability separately retained',copy=True)
    return key
def project(points,K,pose,shape):
    K=calibration(K);R,T=rigid(pose);h,w=map(int,shape)
    if h<=0 or w<=0:raise ValueError('invalid image geometry')
    cam=points@R.T+T
    idx,u,v=proj(cam,*K,w,h)
    depth=np.full(h*w,np.inf,np.float64)
    np.minimum.at(depth,v*w+u,cam[idx,2])
    depth[~np.isfinite(depth)]=0
    return depth.reshape(h,w)
def historical(snapshot,source_sha,start_s,asof_s,K,pose,shape,*,clock,frame,history=5):
    if not isinstance(history,int) or not 1<=history<=5:raise ValueError('history between 1 and 5')
    selections=snapshot.query(source_sha,start_s,np.nextafter(asof_s,np.inf),asof_s,modality='spatial',encoder_id=ENCODER)
    selections=sorted(selections,key=lambda s:float(s.spans[0,0]),reverse=True)[:history]
    # Snapshot identity is verified; explicitly check coordinate and clock domains.
    for selection in selections:
        entry=selection.stream
        if entry.stream_id not in snapshot.spatial_domains or snapshot.spatial_domains[entry.stream_id]!=(clock,frame):raise ValueError('coordinate/time domain mismatch')
    if not selections:return {'status':'unknown','reason':'no prior observation','depths':{},'keys':[]}
    v=np.stack([project(s.values[0],K,pose,shape) for s in selections])
    valid=v>0
    nearest=np.min(np.where(valid,v,np.inf),axis=0);nearest[~np.isfinite(nearest)]=0
    # Ordinary lower median and simple newest-preserve fill; no fabricated surfaces.
    n=valid.sum(0);order=np.sort(np.where(valid,v,np.inf),axis=0)
    median=np.take_along_axis(order,np.maximum((n-1)//2,0)[None],axis=0)[0];median[n==0]=0
    fill=v[0].copy()
    for a in v[1:]:fill=np.where(fill>0,fill,a)
    return {'status':'estimated','reason':'historical surface reprojection; zero means unknown','keys':[s.stream.stream_id for s in selections],
            'depths':{'latest':v[0],'union_zbuffer':nearest,'median':median,'preserve_latest':fill},
            'support':n}
def open_spatial(root,source_sha):
    ix=NativeEvidenceIndex(pathlib.Path(root)/'evidence');snap=ix.snapshot(source_sha)
    snap.spatial_domains={}
    for st,*_ in snap.streams:
        if st.modality!='spatial' or st.encoder_id!=ENCODER:continue
        path=pathlib.Path(ix.entries[st.stream_id]['provenance_path']);path=path if path.is_absolute() else ix.root/path
        meta=json.load(open(path/'manifest.json'))['metadata']
        snap.spatial_domains[st.stream_id]=(meta['clock'],meta['frame'])
    return ix,snap
def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='cmd',required=True)
    ad=sub.add_parser('admit');ad.add_argument('root');ad.add_argument('source_sha');ad.add_argument('depth_png');ad.add_argument('rgb_png');ad.add_argument('metadata',help='JSON with depth_s,rgb_s,pose_s,K,pose,depth_factor,clock,frame')
    for c in ('inspect','project'):
        q=sub.add_parser(c);q.add_argument('root');q.add_argument('source_sha')
        if c=='project':q.add_argument('request',help='JSON with start_s,asof_s,K,pose,shape,clock,frame');q.add_argument('output')
    a=p.parse_args()
    if a.cmd=='admit':
        print(json.dumps({'stream_id':admit(a.root,a.source_sha,a.depth_png,a.rgb_png,**json.load(open(a.metadata)))}));return
    ix,snap=open_spatial(a.root,a.source_sha)
    if a.cmd=='inspect':print(json.dumps({'verified_streams':len(snap.spatial_domains),'source_sha':a.source_sha,'native_points':sum(int(v.shape[1]) for st,v,*_ in snap.streams if st.stream_id in snap.spatial_domains),'domains':sorted(set(snap.spatial_domains.values()))}))
    else:
        r=historical(snap,a.source_sha,**json.load(open(a.request)))
        np.savez(a.output,**r.pop('depths'),**({'support':r.pop('support')} if 'support' in r else {}))
        print(json.dumps(r))
if __name__=='__main__':main()
