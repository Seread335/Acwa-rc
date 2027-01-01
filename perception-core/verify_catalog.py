"""Verify same-cache catalog parity on actual existing observations (no generated data)."""
import argparse, hashlib, json, pathlib, time
import numpy as np
from catalog import Catalog,AV_CLOCK

def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root')
    p.add_argument('--spatial-request',action='append',nargs=2,metavar=('SOURCE_SHA','JSON'),default=[])
    p.add_argument('--query',action='append',default=[])
    p.add_argument('--xclip-dir',default=str(pathlib.Path(__file__).resolve().parent/'models/xclip'))
    p.add_argument('--clap-dir',default=str(pathlib.Path(__file__).resolve().parent/'models/xxs'))
    a=p.parse_args();t=time.perf_counter();c=Catalog(a.root);count=0;native_count=0;projections=0;readouts=0
    for source,(kind,path,meta) in c.sources.items():
        if kind=='av':
            import session
            root,_,mem=c.av[path]
            for key,r in mem.manifest['records'].items():
                if r['source_sha']!=source:continue
                lo,hi=r['interval_us'];mid=(lo+hi)//2;mod=r['modality']
                for now in (hi-1,hi):
                    x=c.at(source,mid,now,clock=AV_CLOCK)
                    y=session.select(root,source,mid,now)
                    if x[mod]!=y[mod]:raise ValueError('AV causal parity')
                    count+=1
                b=c.native(source,mod,mid,hi,clock=AV_CLOCK)
                timeline=json.loads((root/r['cache_path']/'timeline.json').read_text())
                row=next(x for x in timeline['windows'] if [round(v*1e6) for v in x['span_s']]==[lo,hi])
                if {k:sha(v) for k,v in b['arrays'].items()}!=row['streams'][mod]['hashes']:raise ValueError('AV native parity')
                native_count+=1
        elif kind=='aria':
            sess=c.aria[source];domain=dict(clock=meta['clock'],frame=meta['frame'])
            for row in sess.manifest['rows']:
                at=row['query_ns']
                if at is None:continue
                current=c.at(source,at,at,**domain);earlier=c.at(source,at,at-1,**domain)
                if current!=sess.at(at,at) or earlier!=sess.at(at,at-1):raise ValueError('Aria causal parity')
                for mode,v in row['observations'].items():
                    count+=2
                    if v['status']!='observed':
                        if current[mode]['status']!='unknown' or earlier[mode]['status']!='unknown':raise ValueError('Aria missing observation mismatch')
                        continue
                    if earlier[mode]['reason']!='not_yet_observed':raise ValueError('Aria future evidence')
                    b=c.native(source,mode,at,at,**domain)
                    if b['stream_id']!=v['key'] or {k:sha(x) for k,x in b['arrays'].items()}!=v['hashes'] or any(x.flags.writeable for x in b['arrays'].values()):raise ValueError('Aria native parity')
                    native_count+=1
        elif kind=='acoustic':
            sess=c.acoustic[source];end=sess.manifest['duration_us'];domain=dict(clock=meta['clock'],frame=meta['frame'])
            for at in (0,end//2,end-1):
                actual=c.at(source,at,end,**domain)['audio'];before=c.at(source,at,end-1,**domain)['audio']
                if actual!=sess.at(at,end) or before['status']!='unknown':raise ValueError('acoustic timing parity')
                b=c.native(source,'audio',at,end,**domain)
                if {k:sha(v) for k,v in b['arrays'].items()}!={k:sha(v) for k,v in sess.arrays.items()} or any(x.flags.writeable for x in b['arrays'].values()):raise ValueError('acoustic native parity')
                native_count+=1;count+=2
        else:
            ix,snap=c.spatial[source]
            for st,_,span,avail in snap.streams:
                at=float(span[0,0]);now=float(avail[0]);domain=dict(clock=meta['clock'],frame=meta['frame'])
                x=c.at(source,at,now,**domain)['spatial'];y=c.at(source,at,float(np.nextafter(now,-np.inf)),**domain)['spatial']
                if x['key']!=st.stream_id or y['reason']!='not_yet_observed':raise ValueError('spatial causal parity')
                b=c.native(source,'spatial',at,now,**domain);expected,_=ix.exact_bundle(st.stream_id)
                if b['stream_id']!=st.stream_id or {k:sha(v) for k,v in b['arrays'].items()}!={k:sha(v) for k,v in expected.items()}:raise ValueError('spatial native parity')
                count+=2;native_count+=1
    for source,file in a.spatial_request:
        import spatial_session as sp
        q=json.loads(pathlib.Path(file).read_text());x=c.project(source,q)
        y=sp.historical(c.spatial[source][1],source,**q)
        if x['status']!=y['status'] or x['keys']!=y['keys'] or {k:sha(v) for k,v in x['depths'].items()}!={k:sha(v) for k,v in y['depths'].items()}:raise ValueError('projection parity')
        projections+=len(x['depths'])
    if a.query and c.av:
        from fast_av_timeline import load
        import session
        models,_=load(a.xclip_dir,a.clap_dir);actual=c.search(a.query,models);expected=[]
        for root,_,_ in c.av.values():expected.extend(session.search(root,a.query,models))
        if actual!=expected:raise ValueError('AV query parity')
        readouts=sum(sum(len(v) for v in x['results'].values()) for x in actual)
    print(json.dumps(dict(PASS=True,sources=len(c.sources),records=c.inspect()['records'],native_bundle_checks=native_count,causal_checks=count,projection_array_checks=projections,av_readout_rows=readouts,seconds=time.perf_counter()-t),indent=2))
if __name__=='__main__':main()
