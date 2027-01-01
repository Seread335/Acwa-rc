"""Replay the same actual Aria VRS independently through its native SDK; audit a cache."""
import argparse, csv, hashlib, io, json, pathlib, time, resource, zipfile
import numpy as np
import aria_session as ar
from acwa_world.pcm_stream import native_packets

def pose_independent(archive,pose_indices):
    # Independent quaternion-to-rotation formula; no interpolation.
    from decimal import Decimal
    with zipfile.ZipFile(archive) as z:
        names=[n for n in z.namelist() if pathlib.PurePosixPath(n).name=='open_loop_trajectory.csv']
        if len(names)!=1:raise ValueError('missing open-loop trajectory')
        raw=z.read(names[0])
    out={}
    for i,row in enumerate(csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))):
        if i not in pose_indices:continue
        stamp=Decimal(row['tracking_timestamp_us'])*1000
        if stamp!=stamp.to_integral_value():raise ValueError('pose timestamp not integer ns')
        q=np.array([float(row[k+'_odometry_device']) for k in ['qx','qy','qz','qw']],float);x,y,z,w=q/np.linalg.norm(q)
        R=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
        T=np.eye(4);T[:3,:3]=R;T[:3,3]=[float(row[k+'_odometry_device']) for k in ['tx','ty','tz']]
        out[i]=(int(stamp),T)
    if set(out)!=set(pose_indices):raise ValueError('missing declared pose')
    return hashlib.sha256(raw).hexdigest(),out

def run(cache,vrs,mps):
    import cv2
    cv2.setNumThreads(2);t=time.perf_counter();s=ar.AriaSession(cache);m=s.manifest
    if ar.digest(vrs)!=m['source_sha'] or ar.digest(mps)!=m['pose_archive_sha']:raise ValueError('source identity mismatch')
    # New provider instance; decode source only for permitted native sensor streams.
    p=ar.source_provider(vrs);c=ar.setup(p);pt,poses,poseinfo=ar.open_poses(mps)
    selection=ar.read(s.root/'selection.json')['rows']
    if len(selection)<1:raise ValueError('empty selection')
    # Verify metadata selection exactly using actual original RGB/stereo/pose timestamps.
    stride=selection[1]['rgb_index']-selection[0]['rgb_index'] if len(selection)>1 else 1
    if ar.slots(c,pt,len(selection),stride)!=selection:raise ValueError('original selection mismatch')
    cs,ip=pose_independent(mps,{row['pose_index'] for row in m['rows'] if 'pose_index' in row})
    if cs!=poseinfo['csv_sha256'] or cs!=m['pose_info']['csv_sha256']:raise ValueError('pose source mismatch')
    pc=[];tt=[]
    for pcm,ts in native_packets(p,c['mic']):pc.append(pcm);tt.append(ts)
    pcm=np.concatenate(pc);times=np.concatenate(tt)
    if np.any(np.diff(times)<=0) or ar.sha(pcm)!=m['native_audio_integrity']['pcm_sha256'] or ar.sha(times)!=m['native_audio_integrity']['timestamps_sha256']:raise ValueError('full original PCM/timing mismatch')
    checked=[];counts={k:0 for k in ar.MODS};max_pose=0.;max_points=0.;max_pcm_step=0
    for row in m['rows']:
        at=row['query_ns'];obs=row['observations'];report=dict(rgb_index=row['rgb_index'],query_ns=at,observations={})
        if at is None:checked.append(report);continue
        for mode,v in obs.items():
            if v['status']!='observed':report['observations'][mode]=v;continue
            a=s.native(mode,at,at)['arrays']
            if mode=='video':
                src=ar.image(p,c['rgbid'],row['rgb_index'],at,(1920,2560,3))
                if ar.sha(src[None])!=v['hashes']['rgb_u8']:raise ValueError('native RGB decode mismatch')
                report['observations'][mode]=dict(rgb_sha=ar.sha(src[None]))
            elif mode=='audio':
                lo,hi=map(int,a['sample_range'][0])
                end=int(np.searchsorted(times,at,side='right'))
                if hi!=end or lo!=end-8000 or not np.array_equal(pcm[lo:hi],a['pcm_s16'][0]) or not np.array_equal(times[lo:hi],a['sample_times_ns'][0]):raise ValueError('second source sample window mismatch')
                max_pcm_step=max(max_pcm_step,int(np.diff(times[lo:hi]).max()))
                report['observations'][mode]=dict(pcm_sha=ar.sha(pcm[None,lo:hi]),sample_times_sha=ar.sha(times[None,lo:hi]),sample_start=lo,sample_end=hi,first_ns=int(times[lo]),last_ns=int(times[hi-1]),max_step_ns=int(np.diff(times[lo:hi]).max()))
            else:
                independent_t,T=ip[row['pose_index']]
                if independent_t!=row['pose_ns']:raise ValueError('independent pose time mismatch')
                pose_error=float(np.max(abs(T-a['T_odom_device'][0])));max_pose=max(max_pose,pose_error)
                if pose_error>1e-12:raise ValueError('independent pose conversion mismatch')
                regenerated=ar.spatial_arrays(p,c,row,poses)
                if {k:ar.sha(x) for k,x in regenerated.items()}!=v['hashes']:raise ValueError('second stereo decode/estimate mismatch')
                z=a['estimated_depth_m'][0];K=a['intrinsics'][0];y,x=np.where(np.isfinite(z)&(z>0));depth=z[y,x].astype(float)
                local=np.stack([(x-K[2])*depth/K[0],(y-K[3])*depth/K[1],depth,np.ones(len(depth))],axis=0)
                world=(a['T_odom_rect_camera'][0]@local)[:3].T
                err=float(np.max(abs(world-a['estimated_world_points_m'][0])));max_points=max(max_points,err)
                if err>1e-10:raise ValueError('independent backprojection mismatch')
                report['observations'][mode]=dict(hashes={k:ar.sha(x) for k,x in regenerated.items()},pose_time_ns=independent_t,pose_error=pose_error,backprojection_error_m=err,points=len(depth))
            counts[mode]+=1
        checked.append(report)
    if counts!=s.counts:raise ValueError('incomplete source audit')
    return dict(PASS=True,counts=counts,aligned_slots=s.complete,points=s.points,full_pcm_samples_per_channel=len(times),full_pcm_sha=ar.sha(pcm),full_times_sha=ar.sha(times),max_pcm_timestamp_step_ns=max_pcm_step,max_independent_pose_error=max_pose,max_independent_backproject_error_m=max_points,rows=checked,seconds=time.perf_counter()-t,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('cache');p.add_argument('vrs');p.add_argument('mps');a=p.parse_args()
    print(json.dumps(run(a.cache,a.vrs,a.mps),indent=2))
if __name__=='__main__':main()
