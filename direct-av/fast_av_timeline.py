"""Research prototype: aligned native audio and visual evidence, no ASR, no event presence claim."""
import argparse, pathlib,sys,time,resource,shutil,json, tempfile, math
import numpy as np, torch,av
P=pathlib.Path(__file__).resolve().parent

sys.path.insert(0,str(P))
from visual_specialist import load_xclip,decode_source,choices,extract,xclip_encode,XREV,XSHA,NativeEvidenceIndex,NativeTokenStore,sha,digest
from single_decode import decode_one
from audio_timeline import AudioMemory, waveform, measured, CREV,CSHA
def load(xclip,clap):
    t=time.perf_counter();m,p=load_xclip(xclip);a=AudioMemory(clap,threads=5)
    return (m,p,a),time.perf_counter()-t
def ranks(s):
    r=np.empty(len(s),int);r[np.argsort(-s,kind='stable')]=np.arange(len(s))+1;return r
def score(record,query,aq=None,top=3):
    rows=record['windows']; v=None;a=None
    if query in record['visual_queries']:
        j=record['visual_queries'].index(query);v=np.array([r['visual_score'][j] for r in rows])
    if aq is not None:a=np.array([r['audio_embedding'] for r in rows],np.float32)@aq
    out={}
    if v is not None:out['visual']=v
    if a is not None:out['audio']=a
    if a is not None and v is not None:
        ar,vr=ranks(a),ranks(v);out['rank_mean']=-(ar+vr)/2;out['concordant']=-np.maximum(ar,vr)
    return {k:[{'window':int(i),'span_s':rows[i]['span_s'],'score':float(s[i]),'event_presence':'unknown'} for i in np.argsort(-s,kind='stable')[:top]] for k,s in out.items()}
def qembed(a,text):
    with torch.inference_mode():return a.model.encode_text(a.tokenizer(text),normalize=True).cpu().numpy()
def ingest(src,out,models,queries,single_pass=True,include_tail=True):
    src=pathlib.Path(src);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=False);start=time.perf_counter();m,p,a=models
    sh=digest(src);t=time.perf_counter();picked=None
    if single_pass:pts,raw,tl,sr,origin,picked=decode_one(src)
    else:pts,raw,tl,sr,origin=decode_source(src)
    if not len(raw) or len(pts)<2:raise ValueError('Actual video AND audio required.')
    if not np.isfinite(raw).all() or (len(tl)>1 and np.max(abs(tl[1:,2]-tl[:-1,2]-(tl[:-1,1]-tl[:-1,0])/sr))>1/sr):raise ValueError('Audio gap or invalid sample, no inserted data.')
    w=waveform(raw);copy=out/('original'+src.suffix);shutil.copyfile(src,copy);assert digest(copy)==sh
    np.savez(out/'source_meta.npz',source_video_pts=pts,decoded_pcm=raw,audio_frame_pts=tl,sr=sr,origin=origin)
    meta_s=time.perf_counter()-t
    spans=[];ixs=[];bounds=[];skipped=[]
    end=min(float(pts[-1]+np.median(np.diff(pts))),float(tl[0,2]+len(raw)/sr))
    for j in range(max(int(math.floor(end/2)),0)):
        lo,hi=2*j,2*j+2;aa,bb=round((lo-tl[0,2])*sr),round((hi-tl[0,2])*sr)
        if aa<0 or bb>len(raw):skipped.append([lo,hi,'incomplete audio']);continue
        try:iv=choices(pts,(lo,hi),8)
        except AssertionError:skipped.append([lo,hi,'insufficient distinct frames']);continue
        if lo<pts[0]-1e-6:skipped.append([lo,hi,'incomplete video']);continue
        if np.max(abs(pts[iv]-(lo+(np.arange(8)+.5)/4)))>.125:skipped.append([lo,hi,'irregular video time']);continue
        spans.append([lo,hi]);ixs.append(iv);bounds.append([aa,bb])
    full_count=len(spans)
    tail_start=2*int(math.floor(end/2));tail_span=None
    if include_tail and end-tail_start>1e-9:
        lo,hi=tail_start,end;aa,bb=round((lo-tl[0,2])*sr),round((hi-tl[0,2])*sr)
        if aa<0 or bb>len(raw) or bb-aa<round(.16*sr) or lo<pts[0]-1e-6:
            skipped.append([lo,hi,'tail has insufficient aligned audio/video'])
        else:
            try:
                iv=choices(pts,(lo,hi),8)
                if np.max(abs(pts[iv]-(lo+(np.arange(8)+.5)*(hi-lo)/8)))>(hi-lo)/16:raise AssertionError('irregular tail')
            except AssertionError:skipped.append([lo,hi,'tail has insufficient distinct or regularly spaced actual frames'])
            else:
                tail_span=[lo,hi];spans.append(tail_span);ixs.append(iv);bounds.append([aa,bb])
    if not spans:raise ValueError('No aligned complete or supported partial window')
    t=time.perf_counter()
    if single_pass:
        for span,iv in zip(spans[:full_count],ixs[:full_count]):assert np.array_equal(picked[span[0]//2][0],iv)
        groups=[picked[span[0]//2][1] for span in spans[:full_count]]
        if tail_span is not None:groups.append(extract(src,ixs[-1]))
        pixels=np.concatenate(groups);del picked
    else:pixels=extract(src,np.concatenate(ixs))
    extract_s=time.perf_counter()-t
    # Keep the original complete-window encoder batch unchanged; a partial
    # window gets its own batch so no floating-point changes propagate backward.
    ap=ai=0.;parts=[]
    if full_count:
        x,pp,ii=a.embed(w,sr,bounds[:full_count]);parts.append(x);ap+=pp;ai+=ii
    if tail_span is not None:
        x,pp,ii=a.embed(w,sr,bounds[full_count:]);parts.append(x);ap+=pp;ai+=ii
    av=np.concatenate(parts);q=qembed(a,queries);np.save(out/'clap_query.npy',q,allow_pickle=False)
    t=time.perf_counter();ix=NativeEvidenceIndex(out/'evidence');rows=[];vp=vi=store_s=0.
    for j,(span,iv,ab) in enumerate(zip(spans,ixs,bounds)):
        pv=pixels[8*j:8*j+8];ar,vs,stats=xclip_encode(m,p,pv,queries);vp+=stats['prepare_s'];vi+=stats['model_s']
        ar.update(source_frame_indices=iv,source_frame_pts=pts[iv],pixel_sha=np.array([sha(x) for x in pv]))
        t=time.perf_counter();streams={}
        for modality,arrays,encoder,names in [('video',ar,'microsoft/xclip-base-patch32@'+XREV,[('video_embeds',1),('vision_last_hidden',2),('mit_last_hidden',2)]),('audio',{'native_embedding':av[j:j+1],'source_samples':np.array(ab)},'laion/clap2-xxs-audioxl-s1B@'+CREV,[('native_embedding',1)])]:
            meta={'source_sha256':sh,'encoder_id':encoder,'span_s':span,'source_sample_bounds':ab,'visual_queries':queries if modality=='video' else [],'support':'actual synchronized source; model-specific preprocessing; no ACWA lossy compression'}
            with tempfile.TemporaryDirectory(dir=out) as temp:
                NativeTokenStore(temp).write(arrays,meta);keys=[]
                for name,fa in names:keys.append(ix.register(temp,modality=modality,tensor_key=name,native_dtype=str(arrays[name].dtype),spans=np.tile(span,(int(np.prod(arrays[name].shape[:fa])),1)),available_after_s=span[1],flatten_axes=fa,time_mapping='whole observed 2s window' if j<full_count else 'whole observed terminal partial window',copy=True))
            streams[modality]={'keys':keys,'hashes':{k:sha(v) for k,v in arrays.items()}}
        store_s+=time.perf_counter()-t
        rows.append(dict(span_s=span,available_after_s=span[1],sample_range=ab,visual_score=vs,audio_embedding=av[j].tolist(),measured=measured(w[slice(*ab)]),streams=streams))
    rec=dict(single_pass=single_pass,source_sha256=sh,source_name=src.name,source_origin_s=origin,source_frames=len(pts),pcm_samples_per_channel=len(raw),sr=sr,channels=raw.shape[1],pcm_hash=sha(raw),common_end_s=end,tail_s=end-tail_start,encoded_tail_s=(end-tail_start if tail_span is not None else 0.),unencoded_tail_s=(0. if tail_span is not None else end-tail_start),tail_extra_video_decode=bool(single_pass and tail_span is not None),skipped=skipped,visual_queries=queries,windows=rows,parameters={'xclip':sum(x.numel() for x in m.parameters()),'clap':a.parameters},elapsed_s=time.perf_counter()-start,decode_copy_s=meta_s,extract_s=extract_s,visual_prep_s=vp,visual_forward_s=vi,audio_prep_s=ap,audio_forward_s=ai,store_s=store_s,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    (out/'timeline.json').write_text(json.dumps(rec,indent=2));return rec,q
def main():
    c=argparse.ArgumentParser(description=__doc__);c.add_argument('--xclip-dir',default=str(P/'models/xclip'));c.add_argument('--clap-dir',default=str(P/'audio/models/xxs'));s=c.add_subparsers(dest='command',required=True)
    i=s.add_parser('ingest');i.add_argument('source');i.add_argument('out');i.add_argument('queries',nargs='+')
    q=s.add_parser('search');q.add_argument('index');q.add_argument('query');q.add_argument('--top',type=int,default=3)
    args=c.parse_args()
    if args.command=='ingest':
        m,load_s=load(args.xclip_dir,args.clap_dir);r,q=ingest(args.source,args.out,m,args.queries);print(json.dumps({'model_load_s':load_s,'elapsed_s':r['elapsed_s'],'windows':len(r['windows']),'results':{t:score(r,t,v) for t,v in zip(args.queries,q)}},indent=2))
    else:
        p=pathlib.Path(args.index);r=json.load(open(p/'timeline.json'));assert digest(next(p.glob('original.*')))==r['source_sha256'];ix=NativeEvidenceIndex(p/'evidence')
        for w in r['windows']:
            for mod,stream in w['streams'].items():
                ar,meta=ix.exact_bundle(stream['keys'][0]);assert {k:sha(v) for k,v in ar.items()}==stream['hashes']
                if mod=='audio':assert np.array_equal(ar['native_embedding'][0],np.array(w['audio_embedding'],np.float32))
                else:assert np.allclose(ar['logits_per_video'][0],w['visual_score'],atol=0,rtol=0)
        a=AudioMemory(args.clap_dir,threads=5);q=qembed(a,[args.query])[0];print(json.dumps({'query':args.query,'event_presence':'unknown','visual_query_available':args.query in r['visual_queries'],'results':score(r,args.query,q,args.top)},indent=2))
if __name__=='__main__':main()
