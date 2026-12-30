"""Offline Aria Gen2 synchronized native video/stereo and PCM adapter, actual source only."""
from .runtime import peak_kib
from pathlib import Path
import hashlib,json,time,os,tempfile
import numpy as np
from .state import WorldState
from .scene_core import points,tf,proj,voxel_update
from .audio import describe
def sha(p):return hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
def h(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def stereo_depth(l,r,f,b):
 import cv2
 nd=128;par=dict(numDisparities=nd,blockSize=5,P1=200,P2=800,disp12MaxDiff=1,preFilterCap=31,uniquenessRatio=10,speckleWindowSize=50,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
 dl=cv2.StereoSGBM_create(minDisparity=0,**par).compute(l,r);dr=cv2.StereoSGBM_create(minDisparity=-nd,**par).compute(r,l)
 fl=dl.astype(np.float32)/16.;fr=dr.astype(np.float32)/16.;yy,xx=np.indices(l.shape);xr=np.rint(xx-fl).astype(np.int32);inside=(xr>=0)&(xr<l.shape[1]);xs=np.clip(xr,0,l.shape[1]-1);rr=dr[yy,xs]
 valid=(dl>-16)&(fl>0)&inside&(rr>-(nd+1)*16)&(rr<0)&(np.abs(fl+fr[yy,xs])<=1)
 z=np.full(l.shape,np.nan,np.float32);z[valid]=f*b/fl[valid];valid&=(z>=.25)&(z<=10.);z[~valid]=np.nan
 return z
def history_prior(history,T,K,shape):
 if not history:return np.full(shape,np.nan,np.float32)
 fx,cx,cy=K;out=[]
 inv=np.linalg.inv(T)
 for p in history:
  q=tf(inv,p);i,u,v=proj(q,fx,fx,cx,cy,shape[1],shape[0]);z=np.full(np.prod(shape),np.inf,np.float32)
  np.minimum.at(z,v*shape[1]+u,q[i,2].astype(np.float32));z[~np.isfinite(z)]=np.nan;out.append(z.reshape(shape))
 a=np.stack(out);n=np.isfinite(a).sum(0);s=np.sort(np.where(np.isfinite(a),a,np.inf),axis=0);m=np.take_along_axis(s,np.maximum((n-1)//2,0)[None],axis=0)[0];m[~np.isfinite(m)]=np.nan;return m
def run(vrs,pose_file,out,recording_id='aria-real',limit=None,stride=5,expected_sha=None,stream_audio=False,stream_output=False,optimization="none",tokens=False):
 if optimization not in ("none","ab","abc","audit","validated_fast"):raise ValueError("unknown optimization")
 if optimization!="none" and not stream_output:raise ValueError("fast optimization requires stream output")
 if tokens and not stream_output:raise ValueError("tokens require --stream")
 if stream_output:stream_audio=True
 if not stream_audio:return _run(vrs,pose_file,out,recording_id,limit,stride,expected_sha,False,False,optimization,tokens)
 out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
 if out.exists() and (not out.is_dir() or any(out.iterdir())):raise FileExistsError('stream output must be new or empty')
 with tempfile.TemporaryDirectory(prefix='.aria-stream-',dir=out.parent) as td:
  publish=Path(td)/'result';publish.mkdir()
  result=_run(vrs,pose_file,publish,recording_id,limit,stride,expected_sha,True,stream_output,optimization,tokens)
  if out.exists():out.rmdir()
  os.replace(publish,out)
 return result

def _run(vrs,pose_file,out,recording_id='aria-real',limit=None,stride=5,expected_sha=None,stream_audio=False,stream_output=False,optimization="none",tokens=False):
 import cv2
 from projectaria_tools.core import data_provider,calibration,sensor_data
 from projectaria_tools.core.image import InterpolationMethod
 from .aria_rectify import create_scanline_rectified_cameras,fisheye_to_linear_calib,rectify_stereo_pair,compute_T_device_rectCam
 start=time.perf_counter();cpu=time.process_time();cv2.setNumThreads(2);out=Path(out);out.mkdir(parents=True,exist_ok=True)
 from . import aria_opt
 requested_optimization=optimization
 source_sha=sha(vrs)
 if expected_sha and source_sha!=expected_sha:raise ValueError('VRS source hash mismatch')
 pose_sha=sha(pose_file);optimization_scope=None
 if optimization=='validated_fast':
  # Exact sparse RGB parity was validated only for this recording/pose/stride,
  # SDK build and Linux x64 Python 3.12. Other sources retain the ordinary path.
  import sys,platform,importlib.metadata
  exact=(source_sha=='52e78d73dfc12b1d551292e0598b2babc7851c83297ebaab318686fb372f5c7f' and pose_sha=='d6834a69b996aac25698e2d741e0bd6bccbdd87d0e90bc71ab6aa3085ad46218' and stride==5 and sys.platform.startswith('linux') and platform.machine()=='x86_64' and sys.version_info[:2]==(3,12) and importlib.metadata.version('projectaria-tools')=='2.4.1' and importlib.metadata.version('opencv-python-headless')=='4.13.0.92' and np.__version__=='2.3.5')
  optimization='abc' if exact else 'none'
  optimization_scope='exact actual prerecorded source/pose/stride and tested SDK versions' if exact else 'ordinary stream fallback: source, pose, stride or runtime differs from validated configuration'
 fast=optimization!='none';sparse=optimization in ('abc','audit');stages={k:0. for k in ('stereo_decode_hash','rectify','stereo_match','rgb_decode_hash','rgb_sample','history','geometry_update','output')}
 median_audit={'frames':0,'seconds':{k:0. for k in aria_opt.MEDIANS}} if optimization=='audit' else None
 color_audit=dict(samples=0,different=0,components=0,max_abs=0) if optimization=='audit' else None
 hash_array=aria_opt.hash_array if fast else h;depth_cache=aria_opt.StereoMatcherCache() if fast else None
 with np.load(pose_file,allow_pickle=False) as f:pt=f['time_ns'];pp=f['T_world_device']
 if pp.shape!=(len(pt),4,4) or (np.diff(pt)<=0).any() or not np.isfinite(pp).all():raise ValueError('invalid provided estimated poses')
 if not np.allclose(pp[:,3,:],[0,0,0,1]) or not np.allclose(pp[:,:3,:3]@pp[:,:3,:3].transpose(0,2,1),np.eye(3),atol=1e-5) or (np.linalg.det(pp[:,:3,:3])<.999).any():raise ValueError('non-rigid poses')
 p=data_provider.create_vrs_data_provider(str(vrs));d=p.get_device_calibration();td=sensor_data.TimeDomain.DEVICE_TIME
 labels=['slam-front-left','slam-front-right'];ids=[p.get_stream_id_from_label(x) for x in labels];cal=[d.get_camera_calib(x) for x in labels];Tc=[d.get_transform_device_sensor(x) for x in labels];Tinv=[x.inverse() for x in Tc];rot=create_scanline_rectified_cameras(*Tinv);size=384
 lin=fisheye_to_linear_calib(cal[0],focal_scale=1.25*size/512,output_width=size,output_height=size,use_original_pp=False);rectT=[compute_T_device_rectCam(Tinv[j],rot[j]).to_matrix() for j in range(2)]
 f=float(lin.get_focal_lengths()[0]);cx,cy=map(float,lin.get_principal_point());base=float(np.linalg.norm(rectT[1][:3,3]-rectT[0][:3,3]));rel=np.linalg.inv(rectT[0])@rectT[1]
 if np.max(abs(rel[:3,:3]-np.eye(3)))>=1e-6 or rel[0,3]<=0 or np.max(abs(rel[1:3,3]))>=1e-6:raise ValueError('invalid rectified calibration')
 ts=[np.asarray(p.get_timestamps_ns(i,td),dtype=np.int64) for i in ids]
 if len(ts[0])!=len(ts[1]) or (abs(ts[0]-ts[1])>1_000_000).any() or not all(c.get_time_offset_sec_device_camera()==0 for c in cal):raise ValueError('unverified stereo timestamp pairing')
 available=np.maximum(*ts)
 rgbid=p.get_stream_id_from_label('camera-rgb');rgbcal=d.get_camera_calib('camera-rgb');rgblinear=fisheye_to_linear_calib(rgbcal,focal_scale=.25,output_width=640,output_height=480,use_original_pp=False);rf,rfy=map(float,rgblinear.get_focal_lengths());rcx,rcy=map(float,rgblinear.get_principal_point());Trgb=d.get_transform_device_sensor('camera-rgb').to_matrix();rt=np.asarray(p.get_timestamps_ns(rgbid,td),np.int64);rgb_cache=aria_opt.SparseRGB(rgblinear,rgbcal) if sparse else None
 # Decode actual raw microphone data, then strictly causal windows only during inference.
 mic=p.get_stream_id_from_label('mic');ac=p.get_audio_configuration(mic)
 if ac.sample_rate!=16000 or ac.num_channels!=8 or int(ac.sample_format)!=5:raise ValueError('unsupported actual microphone format')
 from .pcm_stream import CausalPCM,native_packets
 audio_reader=None;audio_preload_s=0.;audio_query_s=0.;post_query_audit_s=0.;audio_integrity=None
 if stream_audio:
  audio_reader=CausalPCM(native_packets(p,mic))
 else:
  astart=time.perf_counter()
  aud=[];at=[]
  for j in range(p.get_num_data(mic)):
   a,b=p.get_audio_data_by_index(mic,j);v=np.asarray(a.data);t=np.asarray(b.capture_timestamps_ns,np.int64)
   if len(v)!=len(t)*8 or bool(b.audio_muted) or np.max(abs(v.astype(np.int64)))>32768:raise ValueError('invalid or muted original audio block')
   aud.append(v.reshape(-1,8).astype(np.int16));at.append(t)
  pcm=np.concatenate(aud);ats=np.concatenate(at)
  if (np.diff(ats)<=0).any():raise ValueError('non-monotonic source audio')
  audio_hash=h(pcm);audio_time_hash=h(ats)
  audio_preload_s=time.perf_counter()-astart
 state=WorldState(recording_id);hist=[];vox={};previous=None;rows=[];depths=[];priors=[];query=[];stereotimes=[];orig=int(rt[0])
 depthwriter=None;depth_staging_bytes=0
 if stream_output:
  from .aria_output import AriaDepthOutput
  depthwriter=AriaDepthOutput(out)
 token_session=None;token_seconds=0.
 if tokens:
  from .sensor_tokens import SensorTokenSession
  token_session=SensorTokenSession(out,source_sha,pose_sha,dict(stereo_f=f,stereo_cx=cx,stereo_cy=cy,baseline_m=base,rectified_T_device_left=rectT[0].tolist(),rgb_f=[rf,rfy],rgb_c=[rcx,rcy],rgb_T_device=Trgb.tolist(),rgb_rectified_size=[640,480]))
 time_first_state=None
 inds=list(range(0,len(rt),stride));inds=inds[:limit] if limit is not None else inds
 for j in inds:
  t=int(rt[j]);k=int(np.searchsorted(available,t,side='right')-1)
  if k<0 or t-int(available[k])>100_000_000:continue
  st=int(available[k]);pi=int(np.searchsorted(pt,st,side='right')-1)
  if pi<0 or pt[pi]!=st:continue
  qstart=time.perf_counter();Tdev=pp[pi];T=Tdev@rectT[0];a=[];hashes=[]
  for c,id in enumerate(ids):
   im,rec=p.get_image_data_by_index(id,k);v=im.to_numpy_array().copy()
   if rec.capture_timestamp_ns!=ts[c][k] or v.shape!=(512,512) or v.dtype!=np.uint8:raise ValueError('invalid native stereo frame')
   a.append(v);hashes.append(hash_array(v))
  stages['stereo_decode_hash']+=time.perf_counter()-qstart;qstart=time.perf_counter()
  l,r=rectify_stereo_pair(*a,*cal,lin,lin,*rot)
  stages['rectify']+=time.perf_counter()-qstart;qstart=time.perf_counter();z=depth_cache.depth(l,r,f,base) if fast else stereo_depth(l,r,f,base)
  stages['stereo_match']+=time.perf_counter()-qstart;qstart=time.perf_counter()
  im,rr=p.get_image_data_by_index(rgbid,j);raw=im.to_numpy_array()
  if rr.capture_timestamp_ns!=t or raw.shape!=(1920,2560,3):raise ValueError('invalid actual RGB frame')
  hashes.append(hash_array(raw));stages['rgb_decode_hash']+=time.perf_counter()-qstart
  qstart=time.perf_counter();prior=aria_opt.history_prior(hist,T,(f,cx,cy),z.shape,'network',median_audit) if fast else history_prior(hist,T,(f,cx,cy),z.shape);stages['history']+=time.perf_counter()-qstart
  qstart=time.perf_counter();both=np.isfinite(prior)&np.isfinite(z);err=abs(prior[both]-z[both])
  world,sy,sx=points(z,f,cx,cy,3);world=tf(T,world);Pr=tf(np.linalg.inv(Tdev@Trgb),world);ii,u,v=proj(Pr,rf,rfy,rcx,rcy,640,480)
  colors=np.repeat(l[sy,sx,None],3,axis=1).astype(np.float64);stages['geometry_update']+=time.perf_counter()-qstart;qstart=time.perf_counter()
  if sparse:
   actual=rgb_cache.sample(raw,u,v)
   if color_audit is not None:
    rgb=calibration.distort_by_calibration(raw,rgblinear,rgbcal,InterpolationMethod.BILINEAR);reference=rgb[v,u]
    diff=np.abs(actual.astype(np.int16)-reference.astype(np.int16))
    color_audit['samples']+=len(u);color_audit['components']+=diff.size;color_audit['different']+=int(np.count_nonzero(diff));color_audit['max_abs']=max(color_audit['max_abs'],int(diff.max()) if diff.size else 0)
    # Audit always writes ordinary source colors, not unverified candidate.
    actual=reference
   colors[ii]=actual
  else:
   rgb=calibration.distort_by_calibration(raw,rgblinear,rgbcal,InterpolationMethod.BILINEAR);colors[ii]=rgb[v,u]
  stages['rgb_sample']+=time.perf_counter()-qstart;qstart=time.perf_counter();grouping=voxel_update(vox,world,colors,return_grouping=tokens);hist.insert(0,world);hist=hist[:5];stages['geometry_update']+=time.perf_counter()-qstart
  astart=time.perf_counter()
  if audio_reader is not None:
   audio=audio_reader.describe_at(t,previous)
   if audio is not None:previous=audio
  else:
   end=int(np.searchsorted(ats,t,side='right'));audio=None
   if end>=8000 and t-int(ats[end-1])<=100_000_000 and int(ats[end-1]-ats[end-8000])<=510_000_000:
    chunk=pcm[end-8000:end];audio=describe(chunk,16000,previous);audio.update(window_sha256=h(chunk),first_ns=int(ats[end-8000]),last_ns=int(ats[end-1]),sample_start_index=end-8000,sample_end_exclusive=end,audio_to_query_gap_ns=t-int(ats[end-1]));previous=audio
  audio_query_s+=time.perf_counter()-astart
  scene=dict(query_ns=t,stereo_capture_ns=st,pose_timestamp_ns=int(pt[pi]),stereo_gap_ns=int(abs(ts[0][k]-ts[1][k])),source_hashes=hashes,pose_sha256=pose_sha,rgb_frame_index=j,stereo_pair_index=k,current_depth_valid=int(np.isfinite(z).sum()),historical_depth_valid=int(np.isfinite(prior).sum()),common_depth_count=int(both.sum()),prior_current_mae_m=float(err.mean()) if len(err) else None,map_voxels=len(vox),audio=audio,depth_kind='stereo LR-consistent estimate, not physical truth',coordinate_frame='estimated Basalt world')
  frame=state.step((t-orig)/1e9,[],scene_update={'surface_voxels':vox,'spatial_history':hist,'audio_latest':audio},scene_summary=scene);rows.append(frame);query.append(t);stereotimes.append(st)
  if token_session is not None:
   tt=time.perf_counter();token_session.append(grouping,vox,ii,scene);token_seconds+=time.perf_counter()-tt
  qstart=time.perf_counter()
  if depthwriter is not None:depthwriter.append(z,prior)
  else:depths.append(z);priors.append(prior)
  stages['output']+=time.perf_counter()-qstart
  if time_first_state is None:time_first_state=time.perf_counter()-start
  if len(rows)%10==0:print('ARIA',len(rows),len(vox),scene['current_depth_valid'],flush=True)
 if not rows:raise ValueError('no matched actual observations')
 if audio_reader is not None:
  astart=time.perf_counter();audio_integrity=audio_reader.finish_audit();post_query_audit_s=time.perf_counter()-astart
  audio_hash=audio_integrity['pcm_sha256'];audio_time_hash=audio_integrity['timestamps_sha256'];audio_n=audio_integrity['samples_per_channel']
 else:audio_n=len(ats)

 xyz=np.array([x[0]/x[2] for x in vox.values()],np.float32);color=np.array([np.rint(x[1]/x[2]).clip(0,255) for x in vox.values()],np.uint8);support=np.array([x[2] for x in vox.values()],np.int32)
 qstart=time.perf_counter()
 if depthwriter is not None:depth_staging_bytes=depthwriter.save(out/'depth_output.npz',query,stereotimes)
 else:np.savez_compressed(out/'depth_output.npz',query_ns=np.asarray(query,np.int64),stereo_ns=np.asarray(stereotimes,np.int64),depth=np.stack(depths),historical_prediction_m=np.stack(priors))
 np.savez_compressed(out/'world_map.npz',xyz_m=xyz,rgb_observed=color,distinct_frame_support=support)
 with (out/'frames.jsonl').open('w') as fd:
  for row in rows:fd.write(json.dumps(row,allow_nan=False)+'\n')
 stages['output']+=time.perf_counter()-qstart
 token_metadata=None
 if token_session is not None:
  tt=time.perf_counter();token_metadata=token_session.save();token_seconds+=time.perf_counter()-tt
 summary=dict(requested_optimization=requested_optimization,optimization=optimization,optimization_scope=optimization_scope,stage_wall_s=stages,median_audit=median_audit,color_audit=color_audit,sparse_cache=None if rgb_cache is None else dict(unique_pixels=rgb_cache.misses,samples=rgb_cache.samples,cache_seconds=rgb_cache.cache_seconds,sample_seconds=rgb_cache.sample_seconds),recording_id=recording_id,source_sha256=source_sha,pose_sha256=pose_sha,actual_frames=len(rows),actual_audio_windows=sum(r['scene']['audio'] is not None for r in rows),native_audio_samples_per_channel=audio_n,raw_pcm_sha256=audio_hash,audio_timestamps_sha256=audio_time_hash,stereo_current_valid=sum(r['scene']['current_depth_valid'] for r in rows),map_voxels=len(vox),revisited_voxels=int((support>1).sum()),wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu,peak_kib=peak_kib(),implementation='stream_audio_output' if stream_output else 'stream_audio' if stream_audio else 'legacy_preload',first_state_wall_s=time_first_state,audio_preload_s=audio_preload_s,audio_query_s=audio_query_s,post_query_integrity_audit_s=post_query_audit_s,audio_stream_diagnostics=audio_integrity,depth_staging_bytes=depth_staging_bytes,coordinate_frame='estimated Basalt world; supplied offline VIO poses',scope='actual native RGB/stereo/PCM share clock and state, no audio localization, no learned stereo model, no physical truth claims; no raw media written')
 if tokens:summary.update(sensor_tokens=token_metadata,sensor_token_wall_s=token_seconds)
 (out/'summary.json').write_text(json.dumps(summary,indent=2));return summary
