import os,sys,pathlib,json,hashlib,time,resource
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import cv2
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
import spatial_session as sp
def write(p,x):pathlib.Path(p).write_text(json.dumps(x,indent=2))
def h(p):return sp.digest(p)
def table(path):
    return [l.split() for l in path.read_text().splitlines() if l.strip() and not l.startswith('#')]
def pose(row):
    p=np.array(row[1:],float);R=Rotation.from_quat(p[3:]).as_matrix().T;T=-R@p[:3]
    return R,T
def metric(pred,truth,v,common):
    a=v&(pred>0)
    e=np.abs(pred-truth)
    return dict(valid=int(v.sum()),covered=int(a.sum()),common=int(common.sum()),
     error_sum_m=float(e[a].sum()),common_error_sum_m=float(e[common].sum()),within10=int((a&(e<=.1)).sum()),
     coverage=float(a.sum()/v.sum()),within10_fraction=float((a&(e<=.1)).sum()/v.sum()),
     mae_m=float(e[a].mean()) if a.any() else None,common_mae_m=float(e[common].mean()) if common.any() else None)
def main():
    t=time.perf_counter();scope=json.load(open('scope.json'))
    sr=json.load(open('source-receipts.json'));a=[a for a in sr if a['label']=='archive'][0];b=json.load(open('parallel-receipt.json'))
    assert a['sha256']==b['sha256'] and a['bytes']==b['bytes']==scope['publisher_head']['bytes']
    source=a['sha256'];root=next(pathlib.Path('.').glob('rgbd_dataset_freiburg3_structure_texture_far'))
    gt=table(root/'groundtruth.txt');g2=table(pathlib.Path('gt.bin'))
    assert gt==g2, 'groundtruth differences not just whitespace'
    d=table(root/'depth.txt');r=table(root/'rgb.txt');dt=np.array([float(x[0]) for x in d]);rt=np.array([float(x[0]) for x in r]);pt=np.array([float(x[0]) for x in gt])
    assert np.all(np.diff(dt)>0) and np.all(np.diff(rt)>0) and np.all(np.diff(pt)>0)
    rows=[]
    for s in scope['rows']:
        j=int(np.argmin(abs(dt-s['target_time_s']))); k=int(np.argmin(abs(rt-dt[j])));l=int(np.searchsorted(pt,dt[j],side='right')-1)
        missing=abs(dt[j]-s['target_time_s'])>.025 or l<0 or dt[j]-pt[l]>.020 or (s['phase']=='OBSERVE' and abs(rt[k]-dt[j])>.035)
        record=dict(**s,status='unknown' if missing else 'selected',depth_s=float(dt[j]),depth_file=d[j][1],pose_s=float(pt[l]),pose_row=gt[l])
        if s['phase']=='OBSERVE':record.update(rgb_s=float(rt[k]),rgb_file=r[k][1])
        rows.append(record)
    write('selection.json',dict(source_sha=source,groundtruth_archive_sha=h(root/'groundtruth.txt'),groundtruth_standalone_sha=h('gt.bin'),groundtruth_rows_exact=gt==g2,rows=rows))
    print('selection frozen',h('selection.json'),[(p,sum(x['phase']==p and x['status']=='selected' for x in rows)) for p in ['OBSERVE','QUERY']],flush=True)
    cache=pathlib.Path('cache');cache.mkdir();K=scope['intrinsics'];shape=tuple(scope['resolution'][::-1]);clock='TUM publisher seconds';frame='TUM motion-capture world metres'
    admissions=[];pointsum=0
    for row in rows:
        if row['status']!='selected' or row['phase']!='OBSERVE':continue
        R,T=pose(row['pose_row'])
        start=time.perf_counter()
        key=sp.admit(cache,source,root/row['depth_file'],root/row['rgb_file'],row['depth_s'],row['rgb_s'],row['pose_s'],K,(R,T),scope['depth_factor'],clock,frame)
        ix=sp.NativeEvidenceIndex(cache/'evidence');ar,m=ix.exact_bundle(key)
        z=cv2.imread(str(root/row['depth_file']),cv2.IMREAD_UNCHANGED);rgb=cv2.imread(str(root/row['rgb_file']),cv2.IMREAD_COLOR)[:,:,::-1]
        assert z.dtype==np.uint16 and np.array_equal(z,ar['depth_u16'][0]) and np.array_equal(rgb,ar['rgb_u8'][0])
        assert z.shape==shape and np.array_equal(ar['sensor_times_s'][0],[row['depth_s'],row['rgb_s'],row['pose_s']])
        # Independent camera-space equations / inverse pose, including every valid point.
        vv,uu=np.where(z>0);zz=z[vv,uu]/scope['depth_factor'];cam=np.column_stack(((uu-K[2])*zz/K[0],(vv-K[3])*zz/K[1],zz))
        independent=Rotation.from_quat(np.array(row['pose_row'][4:],float)).apply(cam)+np.array(row['pose_row'][1:4],float)
        diff=float(np.max(np.abs(independent-ar['world_points_m'][0])));assert diff<1e-10
        assert np.array_equal(ar['point_rgb'][0],rgb[vv,uu])
        repro=sp.project(ar['world_points_m'][0],K,(R,T),shape)
        expected=z.astype(float)/scope['depth_factor'];support=expected>.1
        assert np.max(abs(repro[support]-expected[support]))<1e-10
        pointsum+=len(zz)
        admissions.append(dict(slot=row['slot'],key=key,depth_s=row['depth_s'],available_after_s=m['available_after_s'],points=len(zz),
           hashes={k:sp.sha(v) for k,v in ar.items()},image_hashes=m['source_image_sha256'],transform_max_diff_m=diff,seconds=time.perf_counter()-start))
        if len(admissions)%10==0:print('admitted',len(admissions),flush=True)
    write('admissions.json',admissions)
    ix,snap=sp.open_spatial(cache,source);assert len(snap.spatial_domains)==len(admissions)
    assert sp.historical(snap,source,pt[0]-1,pt[0],K,pose(gt[0]),shape,clock=clock,frame=frame)['status']=='unknown'
    # Save requests and freeze predictions before reading any target image.
    reqs=[];preds=[];pathlib.Path('predictions').mkdir()
    for row in rows:
        if row['phase']!='QUERY' or row['status']!='selected':continue
        R,T=pose(row['pose_row']);req=dict(start_s=float(pt[0]-1),asof_s=row['depth_s'],K=K,pose=[R.tolist(),T.tolist()],shape=list(shape),clock=clock,frame=frame)
        start=time.perf_counter();pred=sp.historical(snap,source,**req);elapsed=time.perf_counter()-start
        eligible=sorted([a for a in admissions if a['available_after_s']<=row['depth_s']],key=lambda a:a['depth_s'],reverse=True)[:5]
        assert pred['keys']==[a['key'] for a in eligible];assert all(a['slot']<row['slot'] for a in eligible)
        if pred['status']!='estimated':continue
        file=pathlib.Path('predictions')/f"{row['slot']}.npz";np.savez(file,**pred['depths'],support=pred['support'])
        reqs.append(dict(slot=row['slot'],request=req,keys=pred['keys'],age_s=[row['depth_s']-a['depth_s'] for a in eligible],file=str(file),file_sha=h(file),hashes={k:sp.sha(v) for k,v in pred['depths'].items()},prediction_s=elapsed))
        print('predicted',row['slot'],elapsed,flush=True)
    write('frozen.json',dict(source=source,selection_sha=h('selection.json'),admissions_sha=h('admissions.json'),predictions=reqs))
    frozen=h('frozen.json');print('FROZEN',frozen,flush=True)
    # Detach entire source before exact readout recheck, then restore only for independent target scoring.
    import shutil
    detached=pathlib.Path('detached-original');root.rename(detached)
    cache.rename('relocated-cache')
    ix2,snap2=sp.open_spatial('relocated-cache',source)
    # Read all original cached arrays after moving cache, no original file accessible by the original path.
    for adm in admissions:
        ar,m=ix2.exact_bundle(adm['key'])
        assert {k:sp.sha(v) for k,v in ar.items()}==adm['hashes']
    for q in reqs:
        pred=sp.historical(snap2,source,**q['request'])
        assert pred['keys']==q['keys']
        assert {k:sp.sha(v) for k,v in pred['depths'].items()}==q['hashes']
    # Verify unknown handling and reject mismatched coordinate-domain queries.
    if reqs:
        q=reqs[0]['request'].copy();q['frame']='incorrect coordinate frame'
        try:sp.historical(snap2,source,**q)
        except ValueError:pass
        else:raise AssertionError('domain mismatch admitted')
    metrics=[]
    for q in reqs:
        row=rows[q['slot']];path=detached/row['depth_file']
        z=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
        with Image.open(path) as img:assert np.array_equal(z,np.array(img))
        truth=z.astype(float)/scope['depth_factor'];v=truth>0
        assert frozen==h('frozen.json') and h(q['file'])==q['file_sha']
        p=np.load(q['file']);models=list(q['hashes']);common=v&np.logical_and.reduce([p[k]>0 for k in models])
        metrics.append(dict(slot=q['slot'],depth_file=row['depth_file'],target_png_sha=h(path),truth_sha=sp.sha(z),
            methods={k:metric(p[k],truth,v,common) for k in models}))
    write('metrics.json',metrics)
    sums={}
    for k in metrics[0]['methods']:
        m=[q['methods'][k] for q in metrics];s={key:sum(x[key] for x in m) for key in ['valid','covered','common','error_sum_m','common_error_sum_m','within10']}
        s.update(coverage=s['covered']/s['valid'],within10_fraction=s['within10']/s['valid'],mae_m=s['error_sum_m']/s['covered'],common_mae_m=s['common_error_sum_m']/s['common'],
        macro_within10=float(np.mean([x['within10_fraction'] for x in m])),macro_coverage=float(np.mean([x['coverage'] for x in m])))
        sums[k]=s
    result=dict(source_sha=source,archive_receipts=[a,b],source_gt_rows=len(gt),admitted=len(admissions),queries=len(reqs),points=pointsum,cache_bytes=sum(p.stat().st_size for p in pathlib.Path('relocated-cache').rglob('*') if p.is_file()),frozen_sha=frozen,methods=sums,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,wall_s=time.perf_counter()-t,mean_query_s=float(np.mean([q['prediction_s'] for q in reqs])),audit='PASS: independent PNG decoder and pose transform for all admitted observations; exact cache-only replay with source detached and relocated cache; frozen predictions before target read; strict source-timeline availability and unknown checks')
    write('result.json',result);print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':
    import argparse, tarfile, shutil
    cli=argparse.ArgumentParser(description="Reproduce the calibrated-only TUM RGB-D experiment using locally downloaded official archives.")
    cli.add_argument("work_dir",help="new empty directory for extracted input, derived cache and evaluation")
    cli.add_argument("archive1");cli.add_argument("archive2",help="independent download of the identical publisher archive")
    cli.add_argument("groundtruth1");cli.add_argument("groundtruth2",help="independent download of the publisher groundtruth text")
    args=cli.parse_args()
    paths=[pathlib.Path(getattr(args,k)).resolve(strict=True) for k in ("archive1","archive2","groundtruth1","groundtruth2")]
    if len(set(paths))!=4:raise ValueError("independent local files are required")
    want=["3f58c707f54c93b68fecd77293630e96a76d7b0f2703eb8ad9cff45ba4bbb81a"]*2+["9012614c9fcc6ac8b1e6908cd771893443d8da23740f73a620f29f88e479b17f"]*2
    if [h(p) for p in paths]!=want:raise ValueError("publisher snapshot checksum mismatch")
    scope_path=pathlib.Path(__file__).resolve().parent/"spatial-eval-scope.json"
    work=pathlib.Path(args.work_dir).resolve();work.mkdir(exist_ok=False,parents=True);os.chdir(work)
    shutil.copyfile(scope_path,"scope.json");shutil.copyfile(paths[2],"gt.bin")
    with tarfile.open(paths[0],"r:gz") as tf:tf.extractall(".",filter="data")
    write("source-receipts.json",[dict(label="archive",bytes=paths[0].stat().st_size,sha256=want[0])])
    write("parallel-receipt.json",dict(bytes=paths[1].stat().st_size,sha256=want[1]))
    main()

