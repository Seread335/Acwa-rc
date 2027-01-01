"""Audit linked native AV representations, exact cache readout and optional re-encoding."""
import argparse,json,pathlib,time,resource
import numpy as np
from catalog import Catalog
import aria_session as ar
import aria_features as f

def compare_readout(a,b,tolerance=1e-6):
    if len(a)!=len(b):raise ValueError('query count mismatch')
    count=0;maxdiff=0.
    for x,y in zip(a,b):
        if {k:v for k,v in x.items() if k!='results'}!={k:v for k,v in y.items() if k!='results'} or set(x['results'])!=set(y['results']):raise ValueError('query metadata mismatch')
        for k,u in x['results'].items():
            v=y['results'][k]
            if len(u)!=len(v):raise ValueError('rank count mismatch')
            for m,n in zip(u,v):
                if {k:v for k,v in m.items() if k!='score'}!={k:v for k,v in n.items() if k!='score'}:raise ValueError('rank metadata mismatch')
                maxdiff=max(maxdiff,abs(m['score']-n['score']));count+=1
    if maxdiff>tolerance:raise ValueError('score tolerance exceeded: '+str(maxdiff))
    return dict(rows=count,max_score_delta=maxdiff)

def run(parent,relative,xclip,clap,reencode=False):
    import torch
    from fast_av_timeline import load,waveform
    from visual_specialist import xclip_encode
    start=time.perf_counter();torch.set_num_threads(5);cat=Catalog(parent);linked=cat.model_features(relative)
    scope,inputs,sess,frames,pcm,ts=f.raw_open(linked.root,cat);domain=dict(clock=ar.CLOCK,frame=ar.FRAME)
    counts={k:0 for k in ar.MODS};array_count=0;feature_arrays=0;checks=0;rows=[];bundles=[]
    for r in scope['rows']:
        q=r['query_ns'];now=linked.at(q,q,**domain);early=linked.at(q,q-1,**domain);checks+=1
        if not all(v['status']=='unknown' for v in early.values()):raise ValueError('future query admitted')
        if not all(v['status']=='unknown' for v in linked.at(q+1,q+1,**domain).values()):raise ValueError('unknown query admitted')
        checks+=1
        b={}
        for k,v in now.items():
            if v['status']!='observed':continue
            n=linked.native(k,q,q,**domain)
            if n['stream_id']!=v['key'] or {k:f.sha(x) for k,x in n['arrays'].items()}!=v['hashes'] or any(x.flags.writeable for x in n['arrays'].values()):raise ValueError('native bundle mismatch')
            counts[k]+=1;array_count+=len(n['arrays'])
            if k!='spatial':b[k]=n['arrays'];feature_arrays+=len(n['arrays'])
        if set(b)=={'video','audio'} and now['spatial']['status']=='observed':rows.append(linked.rows[q]);bundles.append(b)
    if not all(v['status']=='unknown' for v in linked.at(q,q,clock='other',frame=ar.FRAME).values()):raise ValueError('wrong clock accepted')
    if not all(v['status']=='unknown' for v in linked.at(q,q,clock=ar.CLOCK,frame='other').values()):raise ValueError('wrong frame accepted')
    checks+=2
    models,ls=load(xclip,clap);queries=scope['new_queries'];end=max(r['query_ns'] for r in scope['rows'])
    t=time.perf_counter();reference=f.ordinary_readout(bundles,queries,models,rows);direct_s=time.perf_counter()-t
    t=time.perf_counter();cached=linked.search(queries,models,asof=end);cached_s=time.perf_counter()-t
    same=compare_readout(reference,cached,0)
    limit=scope['rows'][1]['query_ns'];partial=linked.search(queries,models,asof=limit)
    if any(x['query_ns']>limit for q in partial for rr in q['results'].values() for x in rr):raise ValueError('future readout window')
    result=dict(PASS=True,counts=counts,complete=len(rows),arrays=array_count,feature_arrays=feature_arrays,causal_checks=checks,readout=same,model_load_s=ls,ordinary_query_s=direct_s,linked_query_s=cached_s,reference=reference,cached=cached)
    if reencode:
        model,proc,audio=models;seed=scope['seed_queries'];l,_=inputs['pcm']['sample_range']
        t=time.perf_counter();bounds=[(r['sample_range'][0]-l,r['sample_range'][1]-l) for r in scope['rows'] if r['audio_status']=='selected']
        av,*_=audio.embed(waveform(pcm),16000,bounds);avec={r['query_ns']:av[i:i+1] for i,r in enumerate([r for r in scope['rows'] if r['audio_status']=='selected'])}
        rr=[];bb=[];hash_counts={'video':{'exact':0,'total':0},'audio':{'exact':0,'total':0}};changes=[]
        for r in scope['rows']:
            q=r['query_ns']
            if r['video_status']!='selected' or r['audio_status']!='selected' or r['spatial_status']!='observed':continue
            pix=np.stack([frames[i] for i in r['frame_indices']]);a,_,_=xclip_encode(model,proc,pix,seed)
            a.update(source_frame_indices=np.array(r['frame_indices'],np.int64),source_frame_times_ns=np.array(r['frame_times_ns'],np.int64),pixel_sha=np.array([inputs['frames'][str(i)]['array_sha'] for i in r['frame_indices']]))
            b=dict(native_embedding=avec[q],source_sample_range=np.array(r['sample_range'],np.int64),source_support_ns=np.array(r['audio_support_ns'],np.int64))
            for mode,arr in [('video',a),('audio',b)]:
                ref=linked.rows[q][mode]['hashes']
                if set(arr)!=set(ref):raise ValueError('re-encoded native array names mismatch')
                for k,v in arr.items():
                    h=f.sha(v);hash_counts[mode]['total']+=1
                    if h==ref[k]:hash_counts[mode]['exact']+=1
                    else:changes.append(dict(query_ns=q,modality=mode,array=k,previous=ref[k],current=h))
            rr.append(linked.rows[q]);bb.append(dict(video=a,audio=b))
        read=f.ordinary_readout(bb,queries,models,rr)
        result.update(reencode_s=time.perf_counter()-t,reencode_hashes=hash_counts,changed_arrays=changes,reencode_readout=compare_readout(reference,read),reencoded=read)
    result.update(seconds=time.perf_counter()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    return result
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('parent');p.add_argument('relative');p.add_argument('--xclip-dir',default=str(pathlib.Path(__file__).resolve().parent/'models/xclip'));p.add_argument('--clap-dir',default=str(pathlib.Path(__file__).resolve().parent/'models/xxs'));p.add_argument('--reencode',action='store_true');a=p.parse_args()
    print(json.dumps(run(a.parent,a.relative,a.xclip_dir,a.clap_dir,a.reencode),indent=2))
if __name__=='__main__':main()
