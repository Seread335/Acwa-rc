"""Model-native AV windows linked to an immutable same-recording Aria spatial cache.

Raw source frames and PCM are retained losslessly. XCLIP samples eight physical
frames per window; CLAP is a waveform encoder. Relative text readout scores are
not event labels. Spatial values remain calibrated stereo estimates, not truth.
"""
import argparse,hashlib,json,pathlib,sys,time,resource,tempfile
import numpy as np
P=pathlib.Path(__file__).resolve().parent
sys.path[:0]=[str(P.parent),str(P.parent/'direct-av'),str(P.parent/'direct-av'/'native')]
from catalog import Catalog,child,safe_tree,checked_index,hexsha
import aria_session as ar
from acwa_native.store import NativeTokenStore,digest
from acwa_native.index import NativeEvidenceIndex
SCHEMA='acwa/aria-model-features/1'
XID='microsoft/xclip-base-patch32@a2e27a78a2b5d802e894b8a1ef14f3a8ce490963'
CID='laion/clap2-xxs-audioxl-s1B@2557ac6ae340055f69cf6c2213899a123817d776'
def read(p):return json.loads(pathlib.Path(p).read_text())
def write(p,v):pathlib.Path(p).write_text(json.dumps(v,indent=2))
def sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def unknown(reason):return dict(status='unknown',reason=reason)
def source_link(cat,source):
    if source not in cat.aria:raise ValueError('Aria source not in parent catalog')
    sess=cat.aria[source]
    return sess,digest(sess.root/'aria-session.json')

def get_scope(root):
    v=read(root/'scope.json')
    if v['encoder_refs']!={'XCLIP':XID,'CLAP':CID}:raise ValueError('unsupported encoder revision')
    return v

def plan(parent,vrs,indices,seed_queries,new_queries):
    """Metadata-only causal window selection from the actual local recording.

    Does not infer labels or inspect RGB pixel content. The waveform decoder is
    used for exact native sample timestamps, not for selecting by sound content.
    """
    from acwa_world.pcm_stream import native_packets
    cat=Catalog(parent);source=digest(vrs);sess,_=source_link(cat,source)
    p=ar.source_provider(vrs);c=ar.setup(p);ts=np.concatenate([t for _,t in native_packets(p,c['mic'])])
    if sha(ts)!=sess.manifest['native_audio_integrity']['timestamps_sha256']:raise ValueError('source sample times mismatch')
    if not indices or len(set(indices))!=len(indices) or any(type(i)!=int or i<0 or i>=len(c['rt']) for i in indices):raise ValueError('invalid query indices')
    rows=[]
    for j in indices:
        q=int(c['rt'][j]);lo=q-2_000_000_000
        eligible=np.flatnonzero((c['rt']>=lo)&(c['rt']<=q));targets=lo+125_000_000+250_000_000*np.arange(8,dtype=np.int64)
        picks=[int(eligible[np.argmin(abs(c['rt'][eligible]-t))]) for t in targets] if len(eligible) else []
        valid=len(set(picks))==8 and np.all(np.diff(picks)>0) and np.max(abs(c['rt'][picks]-targets))<=125_000_000
        end=int(np.searchsorted(ts,q,side='right'));start=end-32000
        au=start>=0 and int(ts[end-1])<=q and q-int(ts[end-1])<=100_000_000 and np.all(np.diff(ts[start:end])==62500)
        sp=sess.at(q,q)['spatial']
        rows.append(dict(rgb_query_index=j,query_ns=q,window_ns=[lo,q],video_status='selected' if valid else 'unknown',frame_indices=picks,frame_times_ns=[int(c['rt'][i]) for i in picks],audio_status='selected' if au else 'unknown',sample_range=[start,end] if au else None,audio_support_ns=[int(ts[start]),int(ts[end-1])] if au else None,spatial_status=sp['status'],spatial_stream=sp.get('key')))
    return dict(source_sha=source,pose_archive_sha=sess.manifest['pose_archive_sha'],audio_timestamp_sha=sha(ts),rows=rows,encoder_refs={'XCLIP':XID,'CLAP':CID},seed_queries=list(seed_queries),new_queries=list(new_queries))

def prepare(parent,relative,vrs,scope):
    """Read real source only after a metadata window selection has been frozen."""
    from acwa_world.pcm_stream import native_packets
    t=time.perf_counter();cat=Catalog(parent);scope=pathlib.Path(scope);s=read(scope);source=hexsha(s['source_sha'])
    sess,parent_sha=source_link(cat,source)
    if digest(vrs)!=source or s['pose_archive_sha']!=sess.manifest['pose_archive_sha']:raise ValueError('source/pose mismatch')
    root=pathlib.Path(parent).resolve()/relative
    # New directory must be a strict child, not a path escape or symlink.
    rel=pathlib.Path(relative)
    if rel.is_absolute() or not rel.parts or '..' in rel.parts or rel.parts==('.',):raise ValueError('invalid relative feature path')
    if root.exists() or root.is_symlink() or root.parent.resolve()!=pathlib.Path(parent).resolve():raise ValueError('new direct child required')
    root.mkdir();(root/'raw').mkdir()
    (root/'scope.json').write_bytes(scope.read_bytes());get_scope(root)
    p=ar.source_provider(vrs);c=ar.setup(p)
    pcm=[];ts=[]
    for x,y in native_packets(p,c['mic']):pcm.append(x);ts.append(y)
    pcm=np.concatenate(pcm);ts=np.concatenate(ts)
    if sha(ts)!=s['audio_timestamp_sha'] or sha(pcm)!=sess.manifest['native_audio_integrity']['pcm_sha256']:raise ValueError('native source stream mismatch')
    rows=s['rows'];seen=set();frames={};ranges=[]
    origin=int(c['rt'][0])
    for row in rows:
        q=row['query_ns'];j=row['rgb_query_index'];lo,hi=row['window_ns']
        if type(q)!=int or q in seen or q!=int(c['rt'][j]) or [lo,hi]!=[q-2_000_000_000,q]:raise ValueError('invalid frozen window')
        seen.add(q);eligible=np.flatnonzero((c['rt']>=lo)&(c['rt']<=hi));targets=lo+125_000_000+250_000_000*np.arange(8,dtype=np.int64)
        picks=[int(eligible[np.argmin(abs(c['rt'][eligible]-target))]) for target in targets] if len(eligible) else []
        valid=len(set(picks))==8 and np.all(np.diff(picks)>0) and np.max(abs(c['rt'][picks]-targets))<=125_000_000
        if row['video_status']!=('selected' if valid else 'unknown') or picks!=row['frame_indices'] or [int(c['rt'][i]) for i in picks]!=row['frame_times_ns']:raise ValueError('frozen video selection mismatch')
        end=int(np.searchsorted(ts,q,side='right'));start=end-32000
        au=start>=0 and int(ts[end-1])<=q and q-int(ts[end-1])<=100_000_000 and np.all(np.diff(ts[start:end])==62500)
        if row['audio_status']!=('selected' if au else 'unknown'):raise ValueError('frozen audio selection mismatch')
        if au:
            if row['sample_range']!=[start,end] or row['audio_support_ns']!=[int(ts[start]),int(ts[end-1])]:raise ValueError('frozen audio support mismatch')
            ranges.append((start,end))
        parent_sp=sess.at(q,q)['spatial']
        if parent_sp['status']!=row['spatial_status'] or parent_sp.get('key')!=row['spatial_stream']:raise ValueError('frozen geometry link mismatch')
        if valid:
            for idx,stamp in zip(picks,row['frame_times_ns']):
                if str(idx) in frames:continue
                a=ar.image(p,c['rgbid'],idx,stamp,(1920,2560,3));f=root/'raw'/f'rgb-{idx}.npy';np.save(f,a,allow_pickle=False)
                frames[str(idx)]=dict(path=str(f.relative_to(root)),time_ns=stamp,file_sha=digest(f),array_sha=sha(a))
    if not frames or not ranges:raise ValueError('no selected actual AV input')
    start=min(x[0] for x in ranges);end=max(x[1] for x in ranges)
    a=pcm[start:end];times=ts[start:end]
    np.save(root/'raw/pcm.npy',a,allow_pickle=False);np.save(root/'raw/sample-times.npy',times,allow_pickle=False)
    m=dict(schema='acwa/aria-feature-inputs/1',source_sha=source,parent_manifest_sha=parent_sha,scope_sha=digest(root/'scope.json'),origin_ns=origin,frames=frames,pcm=dict(path='raw/pcm.npy',sample_range=[start,end],file_sha=digest(root/'raw/pcm.npy'),array_sha=sha(a),times_path='raw/sample-times.npy',times_file_sha=digest(root/'raw/sample-times.npy'),times_sha=sha(times)))
    write(root/'inputs.json',m)
    return dict(frames=len(frames),frame_selections=sum(len(r['frame_indices']) for r in rows),pcm_samples_per_channel=len(a),raw_bytes=sum(p.stat().st_size for p in (root/'raw').iterdir()),seconds=time.perf_counter()-t)

def raw_open(root,cat):
    root=pathlib.Path(root);safe_tree(root);v=read(root/'inputs.json');s=get_scope(root);sess,parent_sha=source_link(cat,v['source_sha'])
    if v['schema']!='acwa/aria-feature-inputs/1' or v['source_sha']!=s['source_sha'] or v['parent_manifest_sha']!=parent_sha or v['scope_sha']!=digest(root/'scope.json'):raise ValueError('input provenance mismatch')
    expected={str(i):t for row in s['rows'] if row['video_status']=='selected' for i,t in zip(row['frame_indices'],row['frame_times_ns'])}
    if set(expected)!=set(v['frames']):raise ValueError('raw frame set mismatch')
    frames={}
    for k,f in v['frames'].items():
        p=child(root,f['path']);a=np.load(p,mmap_mode='r',allow_pickle=False)
        if f['time_ns']!=expected[k] or digest(p)!=f['file_sha'] or sha(a)!=f['array_sha'] or a.shape!=(1920,2560,3) or a.dtype!=np.uint8:raise ValueError('raw frame integrity')
        frames[int(k)]=a
    f=v['pcm'];pp=child(root,f['path']);tp=child(root,f['times_path']);pcm=np.load(pp,mmap_mode='r',allow_pickle=False);ts=np.load(tp,mmap_mode='r',allow_pickle=False)
    l,h=f['sample_range']
    if pcm.shape!=(h-l,8) or pcm.dtype!=np.int16 or ts.shape!=(h-l,) or ts.dtype!=np.int64 or np.any(np.diff(ts)!=62500) or digest(pp)!=f['file_sha'] or digest(tp)!=f['times_file_sha'] or sha(pcm)!=f['array_sha'] or sha(ts)!=f['times_sha']:raise ValueError('native PCM integrity')
    for r in s['rows']:
        q=r['query_ns'];lo,hi=r['window_ns']
        if type(q)!=int or hi!=q or lo!=q-2_000_000_000 or any(not lo<=t<=q for t in r['frame_times_ns']):raise ValueError('window support invalid')
        if r['video_status']=='selected' and (len(set(r['frame_indices']))!=8 or not np.all(np.diff(r['frame_times_ns'])>0)):raise ValueError('frame support invalid')
        if r['audio_status']=='selected':
            a,b=r['sample_range']
            if not l<=a<b<=h or b-a!=32000 or [int(ts[a-l]),int(ts[b-l-1])]!=r['audio_support_ns'] or ts[b-l-1]>q or q-ts[b-l-1]>100_000_000:raise ValueError('PCM window invalid')
        sp=sess.at(q,q)['spatial']
        if sp['status']!=r['spatial_status'] or sp.get('key')!=r['spatial_stream']:raise ValueError('geometry identity mismatch')
    return s,v,sess,frames,pcm,ts

def verify_source(parent,relative,vrs):
    """A separate SDK decode of the exact original native RGB and PCM inputs."""
    from acwa_world.pcm_stream import native_packets
    t=time.perf_counter();cat=Catalog(parent);root=child(pathlib.Path(parent).resolve(),relative);s,v,_,frames,pcm,ts=raw_open(root,cat)
    if digest(vrs)!=v['source_sha']:raise ValueError('source identity mismatch')
    p=ar.source_provider(vrs);c=ar.setup(p)
    for i,x in frames.items():
        stamp=v['frames'][str(i)]['time_ns']
        if int(c['rt'][i])!=stamp or not np.array_equal(ar.image(p,c['rgbid'],i,stamp,(1920,2560,3)),x):raise ValueError('source RGB mismatch')
    raw=[];times=[]
    for a,b in native_packets(p,c['mic']):raw.append(a);times.append(b)
    raw=np.concatenate(raw);times=np.concatenate(times);l,h=v['pcm']['sample_range']
    if sha(times)!=s['audio_timestamp_sha'] or not np.array_equal(raw[l:h],pcm) or not np.array_equal(times[l:h],ts):raise ValueError('source PCM mismatch')
    return dict(PASS=True,frames=len(frames),samples_per_channel=len(pcm),seconds=time.perf_counter()-t)

def ordinary_readout(bundles,queries,models,rows,top=3):
    from fast_search import visual_readout,qembed,ranks
    model,processor,audio=models;vs,_=visual_readout(model,processor,bundles,queries);aq=qembed(audio,queries)
    av=np.stack([b['audio']['native_embedding'][0] for b in bundles])@aq.T
    out=[]
    for j,q in enumerate(queries):
        sc={k:v[:,j] for k,v in vs.items()};sc['audio']=av[:,j];sc['frame_max_audio_rank_mean']=-(ranks(sc['frame_max'])+ranks(sc['audio']))/2
        out.append(dict(query=q,event_presence='unknown',results={k:[dict(query_ns=rows[int(i)]['query_ns'],score=float(v[i]),event_presence='unknown') for i in np.argsort(-v,kind='stable')[:top]] for k,v in sc.items()}))
    return out

def encode(parent,relative,xclip,clap):
    from fast_av_timeline import load,waveform
    from visual_specialist import xclip_encode
    import torch
    t=time.perf_counter();cat=Catalog(parent);root=child(pathlib.Path(parent).resolve(),relative);s,v,sess,frames,pcm,ts=raw_open(root,cat)
    if (root/'model-features.json').exists() or (root/'evidence').exists():raise FileExistsError('immutable encoding already exists')
    torch.set_num_threads(5);models,load_s=load(xclip,clap);model,proc,audio=models;ix=NativeEvidenceIndex(root/'evidence')
    seed=s['seed_queries'];origin=v['origin_ns'];l,_=v['pcm']['sample_range'];rows=[];complete=[];bundles=[];stats=[]
    audio_rows=[r for r in s['rows'] if r['audio_status']=='selected']
    abounds=[(r['sample_range'][0]-l,r['sample_range'][1]-l) for r in audio_rows]
    a0=time.perf_counter();av,ap,ai=audio.embed(waveform(pcm),16000,abounds);audio_s=time.perf_counter()-a0;avec={r['query_ns']:av[j:j+1] for j,r in enumerate(audio_rows)}
    for r in s['rows']:
        q=r['query_ns'];d=dict(query_ns=q,window_ns=r['window_ns'],spatial_stream=r['spatial_stream'],video=unknown('missing_video'),audio=unknown('missing_audio'));b={}
        if r['video_status']=='selected':
            pix=np.stack([frames[i] for i in r['frame_indices']])
            arrays,_,st=xclip_encode(model,proc,pix,seed);stats.append(st)
            arrays.update(source_frame_indices=np.array(r['frame_indices'],np.int64),source_frame_times_ns=np.array(r['frame_times_ns'],np.int64),pixel_sha=np.array([v['frames'][str(i)]['array_sha'] for i in r['frame_indices']]))
            b['video']=arrays
        if q in avec:b['audio']=dict(native_embedding=avec[q],source_sample_range=np.array(r['sample_range'],np.int64),source_support_ns=np.array(r['audio_support_ns'],np.int64))
        for mode,arrays in b.items():
            support=[r['frame_times_ns'][0],r['frame_times_ns'][-1]] if mode=='video' else r['audio_support_ns']
            hashes={k:sha(x) for k,x in arrays.items()}
            meta=dict(source_sha256=v['source_sha'],encoder_id=XID if mode=='video' else CID,modality=mode,clock=ar.CLOCK,frame=ar.FRAME,query_ns=q,support_ns=support,available_after_ns=q,parent_manifest_sha=v['parent_manifest_sha'],input_manifest_sha=digest(root/'inputs.json'),spatial_stream=r['spatial_stream'],hashes=hashes,seed_queries=seed if mode=='video' else [])
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                NativeTokenStore(tmp).write(arrays,meta)
                key=ix.register(tmp,modality=mode,tensor_key='video_embeds' if mode=='video' else 'native_embedding',native_dtype='float32',spans=[[(support[0]-origin)/1e9,(support[1]-origin)/1e9]],available_after_s=(q-origin)/1e9,time_mapping='relative seconds auxiliary; device integer ns authoritative',copy=True)
            d[mode]=dict(status='observed',key=key,support_ns=support,available_after_ns=q,hashes=hashes)
        rows.append(d)
        if set(b)=={'video','audio'} and r['spatial_status']=='observed':complete.append(d);bundles.append(b)
    ref=ordinary_readout(bundles,s['new_queries'],models,complete)
    m=dict(schema=SCHEMA,source_sha=v['source_sha'],clock=ar.CLOCK,frame=ar.FRAME,parent_manifest_sha=v['parent_manifest_sha'],inputs_sha=digest(root/'inputs.json'),scope_sha=v['scope_sha'],index_sha=digest(root/'evidence/index.json'),encoder_refs=s['encoder_refs'],rows=rows,parameters={'xclip':sum(x.numel() for x in model.parameters()),'clap':audio.parameters})
    write(root/'model-features.json',m)
    return dict(complete=len(complete),rows=len(rows),model_load_s=load_s,audio_s=audio_s,audio_prepare_s=ap,audio_forward_s=ai,video_stats=stats,parameters=m['parameters'],seconds=time.perf_counter()-t,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,reference=ref)

class LinkedAriaFeatures:
    """An explicit source/parent-manifest link; no catalog source duplication."""
    def __init__(self,catalog,relative):
        self.cat=catalog;root=child(catalog.root,relative);self.root=root
        s,v,sess,frames,pcm,ts=raw_open(root,catalog);self.scope=s;self.parent=sess
        m=read(root/'model-features.json');h,raw=checked_index(root/'evidence')
        if m['schema']!=SCHEMA or m['clock']!=ar.CLOCK or m['frame']!=ar.FRAME or m['source_sha']!=v['source_sha'] or m['parent_manifest_sha']!=v['parent_manifest_sha'] or m['inputs_sha']!=digest(root/'inputs.json') or m['scope_sha']!=v['scope_sha'] or m['index_sha']!=h or m['encoder_refs']!=s['encoder_refs']:raise ValueError('feature link changed')
        self.ix=NativeEvidenceIndex(root/'evidence');snap=self.ix.snapshot(m['source_sha']);streams={a[0].stream_id:a for a in snap.streams}
        self.rows={};seen=set()
        if len(m['rows'])!=len(s['rows']):raise ValueError('window count mismatch')
        for row,r in zip(m['rows'],s['rows']):
            q=r['query_ns']
            if row['query_ns']!=q or row['window_ns']!=r['window_ns'] or row['spatial_stream']!=r['spatial_stream'] or q in self.rows:raise ValueError('feature window mismatch')
            self.rows[q]=row
            for mode in ('video','audio'):
                d=row[mode]
                if d['status']=='unknown':
                    if r[mode+'_status']=='selected':raise ValueError('missing selected representation')
                    continue
                if d['status']!='observed' or d['key'] in seen or d['key'] not in streams or d['available_after_ns']!=q:raise ValueError('feature availability mismatch')
                seen.add(d['key']);st,_,span,avail=streams[d['key']];arrays,meta=self.ix.exact_bundle(d['key'])
                support=[r['frame_times_ns'][0],r['frame_times_ns'][-1]] if mode=='video' else r['audio_support_ns']
                if st.modality!=mode or st.encoder_id!=(XID if mode=='video' else CID) or meta['encoder_id']!=st.encoder_id or meta['source_sha256']!=m['source_sha'] or meta['parent_manifest_sha']!=m['parent_manifest_sha'] or meta['input_manifest_sha']!=m['inputs_sha'] or meta['clock']!=ar.CLOCK or meta['frame']!=ar.FRAME or meta['query_ns']!=q or meta['available_after_ns']!=q or meta['support_ns']!=support or d['support_ns']!=support or support[1]>q or meta['spatial_stream']!=row['spatial_stream'] or meta['hashes']!=d['hashes'] or {k:sha(a) for k,a in arrays.items()}!=d['hashes']:raise ValueError('feature provenance mismatch')
                if mode=='video':
                    if meta['seed_queries']!=s['seed_queries'] or arrays['video_embeds'].dtype!=np.float32 or arrays['vision_last_hidden'].dtype!=np.float32 or arrays['mit_last_hidden'].dtype!=np.float32 or arrays['video_embeds'].shape!=(1,512) or arrays['mit_pool'].shape!=(1,512):raise ValueError('visual native format')
                    if arrays['source_frame_indices'].tolist()!=r['frame_indices'] or arrays['source_frame_times_ns'].tolist()!=r['frame_times_ns'] or arrays['pixel_sha'].tolist()!=[v['frames'][str(i)]['array_sha'] for i in r['frame_indices']]:raise ValueError('video frame identity mismatch')
                elif arrays['native_embedding'].shape!=(1,224) or arrays['native_embedding'].dtype!=np.float32 or arrays['source_sample_range'].tolist()!=r['sample_range'] or arrays['source_support_ns'].tolist()!=r['audio_support_ns']:raise ValueError('audio sample identity mismatch')
                if span.tolist()!=[[(support[0]-v['origin_ns'])/1e9,(support[1]-v['origin_ns'])/1e9]] or avail.tolist()!=[(q-v['origin_ns'])/1e9]:raise ValueError('auxiliary clock mismatch')
        if seen!=set(raw['entries']) or seen!=set(streams):raise ValueError('unreferenced native stream')
        self.manifest=m
    def inspect(self):
        return dict(source_sha=self.manifest['source_sha'],clock=ar.CLOCK,frame=ar.FRAME,windows=len(self.rows),complete=sum(r['video']['status']=='observed' and r['audio']['status']=='observed' and r['spatial_stream'] is not None for r in self.rows.values()),native_streams=sum(r[k]['status']=='observed' for r in self.rows.values() for k in ('video','audio')),parameters=self.manifest['parameters'])
    def at(self,at,asof,*,clock,frame):
        if (clock,frame)!=(ar.CLOCK,ar.FRAME):return {k:unknown('coordinate_or_clock_mismatch') for k in ar.MODS}
        if type(at)!=int or type(asof)!=int:raise ValueError('integer device ns required')
        r=self.rows.get(at)
        if r is None:return {k:unknown('missing_observation') for k in ar.MODS}
        if asof<at:return {k:unknown('not_yet_observed') for k in ar.MODS}
        return json.loads(json.dumps(dict(video=r['video'],audio=r['audio'],spatial=self.parent.at(at,asof)['spatial'])))
    def native(self,modality,at,asof,*,clock,frame):
        if modality not in ar.MODS:raise ValueError('unknown modality')
        d=self.at(at,asof,clock=clock,frame=frame)[modality]
        if d['status']!='observed':return d
        if modality=='spatial':return self.parent.native(modality,at,asof)
        a,m=self.ix.exact_bundle(d['key'])
        if {k:sha(x) for k,x in a.items()}!=d['hashes']:raise ValueError('feature changed')
        return dict(status='observed',observation=d,stream_id=d['key'],encoder_id=m['encoder_id'],metadata=m,arrays=a)
    def search(self,queries,models,*,asof,top=3):
        if type(asof)!=int:raise ValueError('integer device ns required')
        b=[];rows=[]
        for q,r in self.rows.items():
            if q>asof or r['video']['status']!='observed' or r['audio']['status']!='observed':continue
            b.append({k:self.native(k,q,asof,clock=ar.CLOCK,frame=ar.FRAME)['arrays'] for k in ('video','audio')});rows.append(r)
        return ordinary_readout(b,queries,models,rows,top) if b else []

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    planp=sub.add_parser('plan');planp.add_argument('parent');planp.add_argument('vrs');planp.add_argument('--indices',nargs='+',type=int,required=True);planp.add_argument('--seed-query',action='append',required=True);planp.add_argument('--new-query',action='append',required=True)
    for name in ('prepare','verify-source','encode','inspect','at','search'):
        q=sub.add_parser(name);q.add_argument('parent');q.add_argument('relative')
        if name in ('prepare','verify-source'):q.add_argument('vrs')
        if name=='prepare':q.add_argument('scope')
        if name in ('encode','search'):
            q.add_argument('--xclip-dir',default=str(P/'models/xclip'));q.add_argument('--clap-dir',default=str(P/'models/xxs'))
        if name=='at':q.add_argument('at',type=int);q.add_argument('asof',type=int);q.add_argument('--clock',required=True);q.add_argument('--frame',required=True)
        if name=='search':q.add_argument('asof',type=int);q.add_argument('queries',nargs='+')
    a=p.parse_args()
    if a.cmd=='plan':r=plan(a.parent,a.vrs,a.indices,a.seed_query,a.new_query)
    elif a.cmd=='prepare':r=prepare(a.parent,a.relative,a.vrs,a.scope)
    elif a.cmd=='verify-source':r=verify_source(a.parent,a.relative,a.vrs)
    elif a.cmd=='encode':r=encode(a.parent,a.relative,a.xclip_dir,a.clap_dir)
    else:
        f=LinkedAriaFeatures(Catalog(a.parent),a.relative)
        if a.cmd=='inspect':r=f.inspect()
        elif a.cmd=='at':r=f.at(a.at,a.asof,clock=a.clock,frame=a.frame)
        else:
            from fast_av_timeline import load
            models,ls=load(a.xclip_dir,a.clap_dir);t=time.perf_counter();r=dict(queries=f.search(a.queries,models,asof=a.asof),load_s=ls,query_s=time.perf_counter()-t)
    print(json.dumps(r,indent=2))
if __name__=='__main__':main()
