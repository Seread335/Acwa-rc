"""Exact cached native audio / unconditioned visual-frame readout for a new text query."""
import pathlib,json,time,resource
import numpy as np,torch
from fast_av_timeline import NativeEvidenceIndex,digest,sha,load_xclip,AudioMemory,qembed,ranks
def verify_index(path):
    p=pathlib.Path(path)
    r=json.load(open(p/'timeline.json'));assert digest(next(p.glob('original.*')))==r['source_sha256']
    z=np.load(p/'source_meta.npz',allow_pickle=False);assert sha(z['decoded_pcm'])==r['pcm_hash']
    ix=NativeEvidenceIndex(p/'evidence');bundles=[]
    for w in r['windows']:
        b={}
        for mod,s in w['streams'].items():
            ar,meta=ix.exact_bundle(s['keys'][0]);assert {k:sha(v) for k,v in ar.items()}==s['hashes']
            assert meta['source_sha256']==r['source_sha256'] and meta['span_s']==w['span_s']
            if mod=='audio':assert np.array_equal(ar['native_embedding'][0],np.array(w['audio_embedding'],np.float32))
            else:assert np.array_equal(ar['logits_per_video'][0],np.array(w['visual_score'],np.float32))
            b[mod]=ar
        bundles.append(b)
    return r,bundles
@torch.inference_mode()
def visual_readout(model,processor,bundles,queries):
    z=processor.tokenizer(queries,padding=True,return_tensors='pt')
    t=model.text_model(**{k:v for k,v in z.items() if k in ('input_ids','attention_mask')},return_dict=True).pooler_output
    txt=torch.nn.functional.normalize(model.text_projection(t),dim=-1)
    means=[];maxes=[];mits=[]
    for b in bundles:
        v=b['video'];vf=torch.nn.functional.normalize(model.visual_projection(torch.from_numpy(v['vision_pool'].copy())),dim=-1)
        mf=torch.nn.functional.normalize(torch.from_numpy(v['mit_pool'].copy()),dim=-1)
        sim=(vf@txt.T).cpu().numpy()
        means.append(sim.mean(0));maxes.append(sim.max(0));mits.append((mf@txt.T).cpu().numpy()[0])
    return {'frame_mean':np.stack(means),'frame_max':np.stack(maxes),'mit_cosine':np.stack(mits)},txt.cpu().numpy()
def search(path,queries,xclip,clap,top=3):
    t=time.perf_counter();r,b=verify_index(path);verify_s=time.perf_counter()-t;t=time.perf_counter()
    m,p=load_xclip(xclip);a=AudioMemory(clap,threads=5);load_s=time.perf_counter()-t;t=time.perf_counter()
    visual,tx=visual_readout(m,p,b,queries);aq=qembed(a,queries)
    audio=np.array([w['audio_embedding'] for w in r['windows']],np.float32)@aq.T
    rows=[]
    for j,q in enumerate(queries):
        scores={k:x[:,j] for k,x in visual.items()};scores['audio']=audio[:,j]
        known=q in r['visual_queries']
        if known:
            k=r['visual_queries'].index(q);scores['visual_conditioned_ingest']=np.array([w['visual_score'][k] for w in r['windows']])
            # Exact cached text pool comparison for the known query; numerical tolerance for different batch shapes.
            orig=m.text_projection(torch.from_numpy(b[0]['video']['text_pool'][k:k+1].copy())).detach()
            orig=torch.nn.functional.normalize(orig,dim=-1).numpy()[0]
            assert np.max(abs(orig-tx[j]))<1e-5
        scores['frame_max_audio_rank_mean']=-(ranks(scores['frame_max'])+ranks(scores['audio']))/2
        result={}
        for k,v in scores.items():
            result[k]=[{'window':int(i),'span_s':r['windows'][i]['span_s'],'score':float(v[i]),'event_presence':'unknown'} for i in np.argsort(-v,kind='stable')[:top]]
        rows.append({'query':q,'event_presence':'unknown','conditioned_visual_available':known,'results':result})
    return {'verify_s':verify_s,'model_load_s':load_s,'query_s':time.perf_counter()-t,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'note':'Unconditioned native video-frame cosine is available for new text. Original conditioned XCLIP video score only for ingest queries. No source re-decode; scores are relative, not probabilities.','queries':rows}
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('index');p.add_argument('queries',nargs='+');p.add_argument('--top',type=int,default=3)
    root=pathlib.Path(__file__).resolve().parent;p.add_argument('--xclip-dir',default=str(root/'models/xclip'));p.add_argument('--clap-dir',default=str(root/'audio/models/xxs'))
    a=p.parse_args();print(json.dumps(search(a.index,a.queries,a.xclip_dir,a.clap_dir,a.top),indent=2))
