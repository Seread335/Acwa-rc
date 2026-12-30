import json,pathlib,hashlib,zipfile,numpy as np,av,subprocess
D=pathlib.Path('reserve/data');O=pathlib.Path('reserve/tokens');scope=json.load(open(D/'scope.json'));q=json.load(open(D/'questions.json'));labels=json.load(open(D/'labels.locked.json'))
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
meta={}
for split in ['train','valid']:
 z=zipfile.ZipFile(pathlib.Path('data')/('mc_question_'+split+'_annotations.zip'));a=json.loads(z.read(z.namelist()[0]));meta.update(a)
checked=0;rawtokens=0;questions=0;maxpool=0;rawframes=0;audio_samples=0;pixel_checked=0
# Predeclared stratified independent re-decode first train and dev round (16 videos); all 64 full source/PCM hashes and pooled token recomputation.
audit_ids={x['id'] for x in scope['rows'] if x['role']=='reserve' and x['round']==0}
for row in scope['rows']:
 n=row['id'];p=O/n
 if not (p/'manifest.json').exists():continue
 assert row['role']=='reserve';m=json.load(open(p/'manifest.json'));receipt=json.load(open(D/(n+'.verified.json')))
 assert sha(D/(n+'.mp4'))==m['source_sha256']==receipt['sha256'] and len(receipt['independent_reads'])==2
 assert all(i['mp4_sha256']==m['source_sha256'] for i in receipt['independent_reads'])
 assert sha(p/'native.npz')==m['native_sha256'] and sha(p/'memory.npz')==m['memory_sha256']
 z=np.load(p/'native.npz');x=np.load(p/'memory.npz')
 def bf(raw):return (raw.astype(np.uint32)<<16).view(np.float32)
 v=bf(z['video_bf16_bits']);a=bf(z['audio_bf16_bits']);assert np.isfinite(v).all() and np.isfinite(a).all()
 t,h,w=z['video_grid_thw'][0];h//=2;w//=2;v=v.reshape(t,h,w,2048)
 pooled=[];loc=[]
 for i in range(t):
  for r,ys in enumerate(np.array_split(np.arange(h),2)):
   for c,xs in enumerate(np.array_split(np.arange(w),2)):
    if ys.size and xs.size:pooled.append(v[i][np.ix_(ys,xs)].mean((0,1)));loc.append([0,float(i*2+1),r,c])
 for i in range(0,len(a),50):pooled.append(a[i:i+50].mean(0));loc.append([1,(i+len(a[i:i+50])/2)/25.,-1,-1])
 order=np.argsort(np.asarray(loc)[:,1],kind='stable');diff=float(np.max(np.abs(np.stack(pooled)[order]-x['memory'])));maxpool=max(maxpool,diff);assert diff<1e-6
 assert np.array_equal(np.array(loc,np.float32)[order],x['location'])
 ref=meta[n]['mc_question'];assert [a['id'] for a in ref]==x['question_ids'].tolist();assert {str(a['id']):a['answer_id'] for a in ref}==labels[n]['correct']
 assert np.isfinite(x['text']).all() and x['text'].shape==(len(ref),3,2048)
 wave=subprocess.check_output(['ffmpeg','-v','error','-i',str(D/(n+'.mp4')),'-map','0:a:0','-ar','16000','-ac','1','-f','f32le','-'])
 assert hashlib.sha256(wave).hexdigest()==m['waveform_sha256'] and len(wave)//4==m['audio_samples']
 if n in audit_ids:
  lookup=dict(zip(m['frame_indices'],zip(m['frame_pts'],m['pixel_sha256'])))
  with av.open(str(D/(n+'.mp4'))) as c:
   first=None
   for i,f in enumerate(c.decode(video=0)):
    if first is None:first=float(f.time)
    if i in lookup:
     pts,hx=lookup[i];assert abs(float(f.time)-first-pts)<1e-8 and hashlib.sha256(f.to_ndarray(format='rgb24').tobytes()).hexdigest()==hx;pixel_checked+=1
 checked+=1;questions+=len(ref);rawtokens+=m['video_native_tokens']+m['audio_native_tokens'];rawframes+=m['native_decoded_frames'];audio_samples+=m['audio_samples']
 assert not m['explicit_q_labels_loaded']
result=dict(actual_clips=checked,actual_native_decoded_frames=rawframes,actual_native_tokens=rawtokens,actual_pcm_samples=audio_samples,official_questions=questions,source_video_SHA_and_double_range_receipts=checked,actual_PCM_redecode_hashes=checked,independent_sampled_pixel_hashes=pixel_checked,all_native_token_pool_max_difference=maxpool,passes=True)
pathlib.Path('reserve/dataset-audit.json').write_text(json.dumps(result,indent=2));print(result)
