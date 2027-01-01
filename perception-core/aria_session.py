"""Same-recording native Aria RGB, microphone and estimated stereo evidence.

Only public/research-authorized real recordings supplied locally. No recognition
model, ASR, synthetic input, or claim of measured/ground-truth stereo depth.
All authoritative query and sensor times are integer device nanoseconds.
"""
import argparse, csv, hashlib, json, pathlib, re, sys, tempfile, time, resource, zipfile
import numpy as np
P=pathlib.Path(__file__).resolve().parent
sys.path[:0]=[str(P.parent),str(P.parent/'direct-av'/'native')]
from acwa_native.store import NativeTokenStore,digest
from acwa_native.index import NativeEvidenceIndex
CLOCK='Aria device nanoseconds'
FRAME='estimated MPS odometry world metres'
SCHEMA='acwa/aria-session/1'
ENCODERS={'video':'acwa/aria-native-rgb/1','audio':'acwa/aria-native-pcm16/1','spatial':'acwa/aria-stereo-sgbm-estimate/1'}
KEYS={'video':'rgb_u8','audio':'pcm_s16','spatial':'estimated_world_points_m'}
MODS=tuple(ENCODERS)

def sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text())
def write(p,v):pathlib.Path(p).write_text(json.dumps(v,indent=2))
def unknown(reason):return {'status':'unknown','reason':reason}

def open_poses(archive):
    """Publisher open-loop trajectory; source timestamps are not interpolated or renamed."""
    from scipy.spatial.transform import Rotation
    from decimal import Decimal
    with zipfile.ZipFile(archive) as z:
        paths=[i.filename for i in z.infolist() if pathlib.PurePosixPath(i.filename).name=='open_loop_trajectory.csv']
        if len(paths)!=1:raise ValueError('expected one official open-loop trajectory CSV')
        raw=z.read(paths[0])
    import io
    table=csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
    have=table.fieldnames or []
    trans=['tx_odometry_device','ty_odometry_device','tz_odometry_device']
    quat=['qx_odometry_device','qy_odometry_device','qz_odometry_device','qw_odometry_device']
    if not set(['tracking_timestamp_us','session_uid',*trans,*quat])<=set(have):raise ValueError('unexpected open-loop pose columns: '+str(have))
    times=[];p=[];q=[];sessions=set()
    for r in table:
        t=Decimal(r['tracking_timestamp_us'])*1000
        if t!=t.to_integral_value():raise ValueError('non-integral pose nanosecond')
        times.append(int(t));p.append([float(r[k]) for k in trans]);q.append([float(r[k]) for k in quat]);sessions.add(r['session_uid'])
    times=np.asarray(times,np.int64);p=np.asarray(p,np.float64);q=np.asarray(q,np.float64)
    if len(sessions)!=1 or not next(iter(sessions),'') or len(times)==0 or np.any(np.diff(times)<=0) or not np.isfinite(p).all() or not np.isfinite(q).all() or not np.allclose(np.linalg.norm(q,axis=1),1,atol=1e-5):raise ValueError('invalid publisher pose values')
    R=Rotation.from_quat(q).as_matrix()
    poses=np.tile(np.eye(4),(len(times),1,1));poses[:,:3,:3]=R;poses[:,:3,3]=p
    return times,poses,dict(zip_member=paths[0],csv_sha256=hashlib.sha256(raw).hexdigest(),rows=len(times),first_ns=int(times[0]),last_ns=int(times[-1]),columns=have,pose_kind='publisher offline open-loop estimated odometry, not measured ground truth or verified live pose')

def source_provider(path):
    from projectaria_tools.core import data_provider
    p=data_provider.create_vrs_data_provider(str(path))
    if p is None:raise ValueError('VRS unavailable')
    return p
def setup(p):
    from projectaria_tools.core import sensor_data
    from acwa_world.aria_rectify import create_scanline_rectified_cameras,fisheye_to_linear_calib,compute_T_device_rectCam
    d=p.get_device_calibration();td=sensor_data.TimeDomain.DEVICE_TIME
    labels=['slam-front-left','slam-front-right'];ids=[p.get_stream_id_from_label(x) for x in labels]
    cal=[d.get_camera_calib(x) for x in labels]
    inv=[d.get_transform_device_sensor(x).inverse() for x in labels];rot=create_scanline_rectified_cameras(*inv)
    size=384;lin=fisheye_to_linear_calib(cal[0],focal_scale=1.25*size/512,output_width=size,output_height=size,use_original_pp=False)
    rect=[compute_T_device_rectCam(inv[j],rot[j]).to_matrix() for j in range(2)]
    f=float(lin.get_focal_lengths()[0]);cx,cy=map(float,lin.get_principal_point());base=float(np.linalg.norm(rect[1][:3,3]-rect[0][:3,3]));rel=np.linalg.inv(rect[0])@rect[1]
    if np.max(abs(rel[:3,:3]-np.eye(3)))>=1e-6 or rel[0,3]<=0 or np.max(abs(rel[1:3,3]))>=1e-6:raise ValueError('invalid rectified calibration')
    ts=[np.asarray(p.get_timestamps_ns(i,td),np.int64) for i in ids]
    if len(ts[0])!=len(ts[1]) or not all(c.get_time_offset_sec_device_camera()==0 for c in cal) or not all(np.all(np.diff(x)>0) for x in ts):raise ValueError('unverified stereo timestamp pairing')
    available=np.maximum(*ts)
    rgbid=p.get_stream_id_from_label('camera-rgb');rt=np.asarray(p.get_timestamps_ns(rgbid,td),np.int64)
    if not len(rt) or np.any(np.diff(rt)<=0):raise ValueError('RGB times invalid')
    mic=p.get_stream_id_from_label('mic');ac=p.get_audio_configuration(mic)
    if ac.sample_rate!=16000 or ac.num_channels!=8 or int(ac.sample_format)!=5:raise ValueError('unsupported native microphone')
    return dict(ids=ids,cal=cal,rot=rot,lin=lin,rect=rect,K=(f,f,cx,cy),base=base,ts=ts,available=available,rgbid=rgbid,rt=rt,mic=mic)
def slots(c,pt,limit,stride):
    rows=[]
    for j in range(0,limit*stride,stride):
        if j>=len(c['rt']):
            rows.append(dict(rgb_index=j,query_ns=None,stereo_status='missing_rgb'));continue
        t=int(c['rt'][j]);k=int(np.searchsorted(c['available'],t,side='right')-1)
        row=dict(rgb_index=j,query_ns=t)
        if k<0 or t-int(c['available'][k])>100_000_000:
            row.update(stereo_status='missing_or_stale_stereo')
        elif abs(int(c['ts'][0][k])-int(c['ts'][1][k]))>1_000_000:
            row.update(stereo_status='stereo_skew_exceeded')
        else:
            st=int(c['available'][k]);pi=int(np.searchsorted(pt,st,side='right')-1)
            row.update(stereo_index=k,stereo_ns=st,left_ns=int(c['ts'][0][k]),right_ns=int(c['ts'][1][k]))
            if pi<0 or st-int(pt[pi])>20_000_000:row.update(stereo_status='missing_or_stale_pose')
            else:row.update(stereo_status='selected',pose_index=pi,pose_ns=int(pt[pi]))
        rows.append(row)
    return rows
def image(p,id,j,t,shape):
    im,rec=p.get_image_data_by_index(id,j);a=im.to_numpy_array().copy()
    if int(rec.capture_timestamp_ns)!=t or a.dtype!=np.uint8 or a.shape!=shape:raise ValueError('native image timing or format changed')
    return a
def spatial_arrays(p,c,row,poses):
    from acwa_world.aria_rectify import rectify_stereo_pair
    from acwa_world.aria import stereo_depth
    from acwa_world.scene_core import points,tf
    k=row['stereo_index'];left,right=[image(p,id,k,row[n],(512,512)) for id,n in zip(c['ids'],['left_ns','right_ns'])]
    l,r=rectify_stereo_pair(left,right,*c['cal'],c['lin'],c['lin'],*c['rot'])
    f,fy,cx,cy=c['K'];z=stereo_depth(l,r,f,c['base'])
    # All valid depth estimates, no subsampling.
    cam,yy,xx=points(z,f,cx,cy,1);T=poses[row['pose_index']]@c['rect'][0];world=tf(T,cam)
    return dict(left_u8=left[None],right_u8=right[None],rectified_left_u8=l[None],rectified_right_u8=r[None],estimated_depth_m=z[None],estimated_world_points_m=world[None],valid_pixel_yx=np.stack([yy,xx],axis=1)[None],T_odom_rect_camera=T[None],T_odom_device=poses[row['pose_index']][None],T_device_rect_camera=c['rect'][0][None],intrinsics=np.array(c['K'],np.float64)[None],baseline_m=np.array([[c['base']]],np.float64),times_ns=np.array([[row['left_ns'],row['right_ns'],row['pose_ns']]],np.int64))
def audio_arrays(window,t):
    if window is None:return None
    pcm,ts,end=window
    if pcm.shape!=(8000,8) or pcm.dtype!=np.int16 or ts.shape!=(8000,) or ts.dtype!=np.int64 or np.any(np.diff(ts)!=62500) or ts[-1]>t or t-ts[-1]>100_000_000 or ts[-1]-ts[0]>510_000_000:return None
    # No padded/duplicated samples; retained native packet timestamps and source sample indexes.
    return dict(pcm_s16=pcm[None].copy(),sample_times_ns=ts[None].copy(),sample_range=np.array([[end-8000,end]],np.int64))

def register(root,ix,source,pose_sha,mode,arrays,query,support,origin):
    hashes={k:sha(v) for k,v in arrays.items()}
    meta=dict(source_sha256=source,encoder_id=ENCODERS[mode],modality=mode,clock=CLOCK,frame=FRAME,query_ns=query,support_ns=support,available_after_ns=query,origin_ns=origin,pose_archive_sha256=pose_sha if mode=='spatial' else None,hashes=hashes,kind='LR-consistent estimated stereo, supplied offline pose; not measured depth' if mode=='spatial' else 'native decoded camera or microphone evidence')
    # The index's seconds are auxiliary; query gating uses exact int64 timestamps above.
    span=[(int(support[0])-origin)/1e9,(int(support[1])-origin)/1e9];avail=(query-origin)/1e9
    with tempfile.TemporaryDirectory(dir=root) as d:
        NativeTokenStore(d).write(arrays,meta)
        key=ix.register(d,modality=mode,tensor_key=KEYS[mode],native_dtype=str(arrays[KEYS[mode]].dtype),spans=[span],available_after_s=avail,time_mapping='auxiliary relative seconds; authoritative integer device ns in session metadata',copy=True)
    return dict(status='observed',key=key,support_ns=support,available_after_ns=query,hashes=hashes,kind=meta['kind'])

def ingest(root,vrs,mps,*,limit=24,stride=5,expected_vrs_sha=None,expected_mps_sha=None):
    import cv2
    from acwa_world.pcm_stream import CausalPCM,native_packets
    if type(limit)!=int or type(stride)!=int or min(limit,stride)<1:raise ValueError('positive selection limits')
    start=time.perf_counter();cv2.setNumThreads(2);root=pathlib.Path(root)
    source=digest(vrs);pose_sha=digest(mps)
    if expected_vrs_sha and source!=expected_vrs_sha or expected_mps_sha and pose_sha!=expected_mps_sha:raise ValueError('source archive checksum mismatch')
    root.mkdir(parents=True,exist_ok=False)
    pt,poses,poseinfo=open_poses(mps);p=source_provider(vrs);c=setup(p)
    rows=slots(c,pt,limit,stride);write(root/'selection.json',dict(source_sha=source,pose_archive_sha=pose_sha,pose=poseinfo,rows=rows))
    ix=NativeEvidenceIndex(root/'evidence');audio=CausalPCM(native_packets(p,c['mic']));origin=int(c['rt'][0]);complete=0;counts={m:0 for m in MODS};points=0;t0=time.perf_counter()
    for row in rows:
        obs={};t=row['query_ns']
        if t is None:
            row['observations']={m:unknown('missing_rgb_query') for m in MODS};continue
        rgb=image(p,c['rgbid'],row['rgb_index'],t,(1920,2560,3))
        obs['video']=register(root,ix,source,pose_sha,'video',dict(rgb_u8=rgb[None],capture_time_ns=np.array([[t]],np.int64)),t,[t,t],origin);counts['video']+=1
        a=audio_arrays(audio.advance(t),t)
        if a is None:obs['audio']=unknown('missing_or_stale_native_pcm')
        else:
            ts=a['sample_times_ns'][0];obs['audio']=register(root,ix,source,pose_sha,'audio',a,t,[int(ts[0]),int(ts[-1])],origin);counts['audio']+=1
        if row['stereo_status']!='selected':obs['spatial']=unknown(row['stereo_status'])
        else:
            sa=spatial_arrays(p,c,row,poses)
            if not len(sa['estimated_world_points_m'][0]):obs['spatial']=unknown('no_valid_stereo_depth')
            else:
                obs['spatial']=register(root,ix,source,pose_sha,'spatial',sa,t,[min(row['left_ns'],row['right_ns']),row['stereo_ns']],origin);counts['spatial']+=1;points+=len(sa['estimated_world_points_m'][0])
        row['observations']=obs;complete+=all(x['status']=='observed' for x in obs.values())
        print('ARIA_NATIVE',row['rgb_index'],[m for m in MODS if obs[m]['status']=='observed'],flush=True,file=sys.stderr)
    aud=audio.finish_audit()
    m=dict(schema=SCHEMA,source_sha=source,pose_archive_sha=pose_sha,pose_info=poseinfo,clock=CLOCK,frame=FRAME,origin_ns=origin,selection_sha=digest(root/'selection.json'),index_sha=digest(root/'evidence/index.json'),rows=rows,modality_counts=counts,complete=complete,points=points,native_audio_integrity=aud)
    write(root/'aria-session.json',m)
    return dict(source_sha=source,slots=len(rows),counts=counts,complete=complete,points=points,bytes=sum(f.stat().st_size for f in root.rglob('*') if f.is_file()),admission_s=time.perf_counter()-start,ingest_s=time.perf_counter()-t0,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,pose=poseinfo)

class AriaSession:
    """Verified exact native bundles with a single device-clock availability domain."""
    def __init__(self,root):
        from catalog import checked_index,safe_tree
        root=pathlib.Path(root).resolve();safe_tree(root);self.root=root;m=read(root/'aria-session.json')
        if m['schema']!=SCHEMA or m['clock']!=CLOCK or m['frame']!=FRAME or not re.fullmatch('[0-9a-f]{64}',m['source_sha']):raise ValueError('invalid Aria session')
        ih,raw=checked_index(root/'evidence')
        if ih!=m['index_sha'] or digest(root/'selection.json')!=m['selection_sha']:raise ValueError('Aria index/selection changed')
        self.ix=NativeEvidenceIndex(root/'evidence');snap=self.ix.snapshot(m['source_sha']);streams={x[0].stream_id:x for x in snap.streams}
        if len(streams)!=len(raw['entries']):raise ValueError('unexpected source stream')
        self.rows={};allkeys=set();counts={k:0 for k in MODS};complete=0;points=0
        skeleton=read(root/'selection.json')
        if skeleton['source_sha']!=m['source_sha'] or skeleton['pose_archive_sha']!=m['pose_archive_sha'] or len(skeleton['rows'])!=len(m['rows']) or not skeleton['rows'] or skeleton['rows'][0]['query_ns']!=m['origin_ns']:raise ValueError('selection provenance mismatch')
        for row,sel in zip(m['rows'],skeleton['rows']):
            if {k:v for k,v in row.items() if k!='observations'}!=sel:raise ValueError('selection changed')
            t=row['query_ns'];obs=row['observations']
            if set(obs)!=set(MODS):raise ValueError('invalid slot modalities')
            if t is None:
                if any(v['status']!='unknown' for v in obs.values()):raise ValueError('missing query has observations')
                continue
            if type(t)!=int or t in self.rows:raise ValueError('invalid query identity')
            self.rows[t]=obs
            complete+=all(v['status']=='observed' for v in obs.values())
            for mode,v in obs.items():
                if v['status']=='unknown':continue
                if v['status']!='observed' or v['key'] in allkeys or v['key'] not in streams:raise ValueError('invalid observed stream')
                allkeys.add(v['key']);st,values,span,avail=streams[v['key']]
                entry=raw['entries'][v['key']];p=root/'evidence'/entry['provenance_path'];man=read(p/'manifest.json');meta=man['metadata']
                if st.modality!=mode or st.encoder_id!=ENCODERS[mode] or meta['clock']!=CLOCK or meta['frame']!=FRAME or meta['query_ns']!=t or meta['available_after_ns']!=t or v['available_after_ns']!=t or meta['support_ns']!=v['support_ns'] or meta['hashes']!=v['hashes'] or meta['source_sha256']!=m['source_sha'] or meta['modality']!=mode or meta['origin_ns']!=m['origin_ns'] or meta['kind']!=v['kind']:raise ValueError('observation identity mismatch')
                support=v['support_ns']
                if len(support)!=2 or any(type(x)!=int for x in support) or not support[0]<=support[1]<=t:raise ValueError('future or invalid support')
                if span.tolist()!=[[(support[0]-m['origin_ns'])/1e9,(support[1]-m['origin_ns'])/1e9]] or avail.tolist()!=[(t-m['origin_ns'])/1e9]:raise ValueError('auxiliary timing map differs from native ns')
                if mode=='video' and support!=[t,t]:raise ValueError('invalid RGB support')
                if mode=='audio' and (t-support[1]>100_000_000 or support[1]-support[0]>510_000_000):raise ValueError('invalid PCM support')
                if mode=='spatial' and (row['pose_ns']>row['stereo_ns'] or row['stereo_ns']-row['pose_ns']>20_000_000 or t-row['stereo_ns']>100_000_000 or abs(row['left_ns']-row['right_ns'])>1_000_000 or row['stereo_ns']!=max(row['left_ns'],row['right_ns']) or support!=[min(row['left_ns'],row['right_ns']),row['stereo_ns']]):raise ValueError('invalid spatial support')
                # File hash/shape/dtype were checked by the index snapshot. Cross-check session's raw numerical hashes, too.
                arrays,_=self.ix.exact_bundle(v['key'])
                if {k:sha(a) for k,a in arrays.items()}!=v['hashes']:raise ValueError('native numerical hash mismatch')
                if mode=='audio':
                    ts=arrays['sample_times_ns'][0];pcm=arrays['pcm_s16'][0]
                    if ts.dtype!=np.int64 or ts.shape!=(8000,) or pcm.dtype!=np.int16 or pcm.shape!=(8000,8) or np.any(np.diff(ts)!=62500) or [int(ts[0]),int(ts[-1])]!=support:raise ValueError('PCM format/timing')
                elif mode=='video':
                    if arrays['rgb_u8'].shape!=(1,1920,2560,3) or arrays['rgb_u8'].dtype!=np.uint8 or arrays['capture_time_ns'].tolist()!=[[t]]:raise ValueError('RGB format/timing')
                else:
                    if arrays['times_ns'].dtype!=np.int64 or arrays['times_ns'].tolist()!=[[row['left_ns'],row['right_ns'],row['pose_ns']]] or meta['pose_archive_sha256']!=m['pose_archive_sha']:raise ValueError('pose/timestamp mismatch')
                    for k in ('left_u8','right_u8','rectified_left_u8','rectified_right_u8'):
                        shape=(1,512,512) if k in ('left_u8','right_u8') else (1,384,384)
                        if arrays[k].shape!=shape or arrays[k].dtype!=np.uint8:raise ValueError('stereo format')
                    z=arrays['estimated_depth_m'];world=arrays['estimated_world_points_m'];pixels=arrays['valid_pixel_yx']
                    if z.shape!=(1,384,384) or z.dtype!=np.float32 or np.isinf(z).any() or np.any((z[np.isfinite(z)]<.25)|(z[np.isfinite(z)]>10)):raise ValueError('estimated depth format')
                    yy,xx=np.where(np.isfinite(z[0]))
                    if world.dtype!=np.float64 or world.shape!=(1,len(yy),3) or not np.isfinite(world).all() or pixels.shape!=(1,len(yy),2) or not np.array_equal(pixels[0],np.stack([yy,xx],axis=1)):raise ValueError('invalid estimated points')
                    for k in ('T_odom_rect_camera','T_odom_device','T_device_rect_camera'):
                        T=arrays[k]
                        if T.shape!=(1,4,4) or not np.isfinite(T).all() or not np.allclose(T[0,3,:],[0,0,0,1]) or not np.allclose(T[0,:3,:3]@T[0,:3,:3].T,np.eye(3),atol=1e-5) or np.linalg.det(T[0,:3,:3])<.999:raise ValueError('invalid spatial transform')
                    if not np.allclose(arrays['T_odom_device'][0]@arrays['T_device_rect_camera'][0],arrays['T_odom_rect_camera'][0],rtol=0,atol=1e-10):raise ValueError('spatial transform mismatch')
                    K=arrays['intrinsics'];b=arrays['baseline_m']
                    if K.shape!=(1,4) or not np.isfinite(K).all() or np.any(K[0,:2]<=0) or b.shape!=(1,1) or not np.isfinite(b).all() or b[0,0]<=0:raise ValueError('invalid calibration')
                    points+=int(values.shape[1])
                counts[mode]+=1
        if allkeys!=set(streams) or counts!=m['modality_counts'] or complete!=m['complete'] or points!=m['points']:raise ValueError('Aria record counts changed')
        self.manifest=m;self.counts=counts;self.complete=complete;self.points=points
    def inspect(self):
        return dict(source_sha=self.manifest['source_sha'],clock=CLOCK,frame=FRAME,records=sum(self.counts.values()),modality_counts=self.counts,aligned_slots=self.complete,selected_slots=len(self.manifest['rows']),estimated_points=self.points)
    def at(self,at,asof):
        if type(at)!=int or type(asof)!=int:raise ValueError('Aria device time requires integer nanoseconds')
        row=self.rows.get(at)
        if row is None:return {m:unknown('missing_observation') for m in MODS}
        return {k:(unknown('not_yet_observed') if v['status']=='observed' and asof<v['available_after_ns'] else json.loads(json.dumps(v))) for k,v in row.items()}
    def native(self,mode,at,asof):
        if mode not in MODS:raise ValueError('unknown modality')
        v=self.at(at,asof)[mode]
        if v['status']!='observed':return v
        a,m=self.ix.exact_bundle(v['key'])
        if {k:sha(x) for k,x in a.items()}!=v['hashes']:raise ValueError('native arrays changed')
        return dict(status='observed',observation=v,stream_id=v['key'],encoder_id=m['encoder_id'],metadata=m,arrays=a)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('ingest');a.add_argument('root');a.add_argument('vrs');a.add_argument('mps');a.add_argument('--limit',type=int,default=24);a.add_argument('--stride',type=int,default=5);a.add_argument('--vrs-sha');a.add_argument('--mps-sha')
    a=sub.add_parser('inspect');a.add_argument('root')
    a=sub.add_parser('at');a.add_argument('root');a.add_argument('at',type=int);a.add_argument('asof',type=int)
    a=p.parse_args()
    if a.cmd=='ingest':r=ingest(a.root,a.vrs,a.mps,limit=a.limit,stride=a.stride,expected_vrs_sha=a.vrs_sha,expected_mps_sha=a.mps_sha)
    else:
        s=AriaSession(a.root);r=s.inspect() if a.cmd=='inspect' else s.at(a.at,a.asof)
    print(json.dumps(r,indent=2))
if __name__=='__main__':main()
