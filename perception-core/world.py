"""Integrated local ACWA evidence-to-host workflow. Existing native stores remain authoritative.
No cross-source time fusion, ASR, or general semantic/AGI claim."""
import argparse, hashlib, json, math, pathlib, sys, time
import numpy as np
from catalog import Catalog, child, safe_tree, AV_CLOCK, unknown
from evidence_memory import EvidenceMemory, WEIGHTS, SHAPES, digest, sha

def __getattr__(name):
    if name=="Runtime":
        from core import Runtime
        return Runtime
    raise AttributeError(name)
P=pathlib.Path(__file__).resolve().parent
SCHEMA='acwa/world-session/1'

def read(p):return json.loads(pathlib.Path(p).read_text())
def verified_single(path):
    safe_tree(path);mem=EvidenceMemory(path/'memory');proof=read(path/'native-proof.json')
    if set(proof)!=set(mem.manifest['records']):raise ValueError('native proof coverage')
    records={}
    for k,r in proof.items():
        m=mem.manifest['records'][k]
        f=child(path/'native',r['file'])
        if digest(f)!=r['sha'] or m['native_file_sha']!=r['sha']:raise ValueError('native proof file hash')
        with np.load(f,allow_pickle=False) as z:
            if set(z.files)!=set(r['arrays']):raise ValueError('native proof keys')
            for name,d in r['arrays'].items():
                a=z[name]
                if sha(a)!=d['sha'] or list(a.shape)!=d['shape'] or a.dtype.str!=d['dtype']:raise ValueError('native proof tensor')
            pool=z['mit_pool'][0] if m['modality']=='video' else z['normalized_pool'][0]
            if not np.array_equal(pool,mem.get(k,m['modality'])):raise ValueError('pooled mismatch')
        records[k]=dict(m)
    return mem,dict(manifest_sha=digest(path/'memory/manifest.json'),native_proof_sha=digest(path/'native-proof.json'),records=records)

def declare(root,singles,catalog,readouts=()):
    root=pathlib.Path(root).resolve();entries=[];seen=set();bound_paths=[]
    for rel in singles:
        path=child(root,rel);bound_paths.append(path);rel=str(path.relative_to(root));_,m=verified_single(path)
        for rec in m['records'].values():
            identity=(rec['source_sha'],rec['modality'])
            if identity in seen:raise ValueError('duplicate single source/modality')
            seen.add(identity)
        entries.append(dict(path=rel,**m))
    cat=None;c=None
    if catalog is not None:
        path=child(root,catalog);bound_paths.append(path);safe_tree(path);c=Catalog(path)
        for source,(kind,_,meta) in c.sources.items():
            for modality in meta['modalities']:
                # An explicit same-recording acoustic timeline may supplement a standalone
                # waveform bridge; no duplicate semantic source/AV or different clock.
                if (source,modality) in seen and not(kind=='acoustic' and modality=='audio' and meta['clock']==AV_CLOCK):raise ValueError('ambiguous source/modality')
        cat=dict(path=str(path.relative_to(root)),sha=digest(path/'catalog.json'))
    if not entries and not cat:raise ValueError('no evidence')
    out=dict(schema=SCHEMA,singles=entries,catalog=cat)
    if readouts:
        from classifier_session import ClassifierSession
        if c is None:raise ValueError('classifier overlay requires an AV catalog')
        overlays=[];keys=set()
        for rel in readouts:
            path=child(root,rel);safe_tree(path)
            if any(path==q or path in q.parents or q in path.parents for q in bound_paths):raise ValueError('overlapping classifier cache')
            bound_paths.append(path);obj=ClassifierSession(path);m=obj.m
            key=(m['source_sha'],m['model_sha'],m['modality'],m['encoder'])
            if key in keys:raise ValueError('duplicate classifier overlay')
            keys.add(key)
            source=m['source_sha']
            if source not in c.sources or c.sources[source][0]!='av':raise ValueError('classifier source needs exact AV base')
            _,base_path,base_meta=c.sources[source]
            if base_meta['clock']!=m['clock'] or base_meta['frame']!=m['frame'] or m['modality'] not in base_meta['modalities']:raise ValueError('classifier/base domain mismatch')
            _,_,mem=c.av[base_path]
            supported={tuple(x['interval_us']):x['available_after_us'] for x in mem.manifest['records'].values() if x['source_sha']==source and x['modality']==m['modality']}
            for span,available in zip(obj.arrays['span_us'],obj.arrays['available_us']):
                k=tuple(map(int,span))
                if k not in supported or int(available)<supported[k]:raise ValueError('classifier interval/availability does not match AV base')
            overlays.append(dict(path=str(path.relative_to(root)),manifest_sha=digest(path/'classifier-session.json'),
                                 source_sha=source,model_sha=m['model_sha'],modality=m['modality'],encoder=m['encoder']))
        out['readouts']=overlays
    return out

class QueryMemory:
    def __init__(self):self.data={}
    def put(self,key,kind,x):
        a=np.ascontiguousarray(x)
        if a.dtype!=np.float32 or a.shape!=SHAPES[kind] or not np.isfinite(a).all():raise ValueError('native adapter boundary')
        self.data[key]=(kind,a.copy())
    def get(self,key,kind):
        if key not in self.data:return None
        k,a=self.data[key]
        if k!=kind:raise TypeError('modality mismatch')
        return a.copy()

def roi_stats(arr,meta,box):
    if not isinstance(box,list) or len(box)!=4 or any(type(x)!=int for x in box):raise ValueError('ROI: [x0,y0,x1,y1] integer pixels')
    x0,y0,x1,y1=box;d=arr['depth_u16'][0];h,w=d.shape
    if not(0<=x0<x1<=w and 0<=y0<y1<=h):raise ValueError('ROI outside image')
    v,u=np.where(d[y0:y1,x0:x1]>0);n=len(v)
    if n<10:return None
    u=u+x0;v=v+y0;z=d[v,u].astype(np.float64)/meta['depth_factor'];fx,fy,cx,cy=arr['intrinsics'][0]
    x=(u-cx)*z/fx;y=(v-cy)*z/fy
    # All eight features calculated from real measured ROI points, in camera frame.
    return np.asarray([np.median(x),np.median(y),np.median(z),np.percentile(z,10),np.percentile(z,90),np.ptp(np.percentile(x,[10,90])),np.ptp(np.percentile(y,[10,90])),np.log1p(n)/10],np.float32)

class World:
    def __init__(self,root,manifest=None):
        self.root=pathlib.Path(root).resolve();m=manifest or read(self.root/'world.json')
        if m['schema']!=SCHEMA:raise ValueError('world schema')
        if declare(self.root,[e['path']for e in m['singles']],m['catalog']['path']if m['catalog']else None,[e['path'] for e in m.get('readouts',[])])!=m:raise ValueError('world evidence changed')
        self.manifest=m;self.single={};self.memory=QueryMemory();self.host=None
        for e in m['singles']:
            mem,_=verified_single(child(self.root,e['path']))
            for k,rec in e['records'].items():self.single[(rec['source_sha'],rec['modality'])]=(mem,k,rec)
        self.catalog=Catalog(child(self.root,m['catalog']['path'])) if m['catalog'] else None
        self.readouts={}
        if m.get('readouts'):
            from classifier_session import ClassifierSession
            for e in m['readouts']:
                obj=ClassifierSession(child(self.root,e['path']))
                self.readouts[(e['source_sha'],e['model_sha'],e['modality'],e['encoder'])]=obj
    @classmethod
    def build(cls,root,singles=(),catalog=None,readouts=()):
        root=pathlib.Path(root).resolve();m=declare(root,singles,catalog,readouts);obj=cls(root,m)
        with (root/'world.json').open('x') as f:json.dump(m,f,indent=2)
        return obj
    def attach(self,model,weights):
        from core import Runtime
        weights=pathlib.Path(weights);self.host=Runtime(model,{k:weights/(k+'.safetensors')for k in WEIGHTS},self.memory)
        return self.host.stats()
    def resolve_av(self,source,kind,at,asof,clock):
        if clock!=AV_CLOCK:return unknown('coordinate_or_clock_mismatch'),None
        if type(at)!=int or type(asof)!=int:raise ValueError('integer microseconds required')
        rec=self.single.get((source,kind))
        if rec:
            mem,k,m=rec;lo,hi=m['interval_us']
            if not lo<=at<hi:return unknown('outside_recording'),None
            if asof<hi:return unknown('not_yet_observed'),None
            return dict(status='observed',interval_us=[lo,hi],source_sha=source,feature_sha=m['feature_sha']),mem.get(k,kind)
        if not self.catalog:return unknown('unknown_source'),None
        if source not in self.catalog.sources or self.catalog.sources[source][0]!='av':return unknown('no_semantic_av_bridge'),None
        r=self.catalog.native(source,kind,at,asof,clock=clock)
        if r['status']!='observed':return r,None
        pool=r['arrays']['mit_pool' if kind=='video' else 'native_embedding'][0]
        return dict(status='observed',source_sha=source,stream_id=r['stream_id'],feature_sha=sha(pool)),pool
    def classifier_native(self,source,model_sha,modality,encoder,at,asof,*,clock,frame=None):
        obj=self.readouts.get((source,model_sha,modality,encoder))
        if obj is None:return unknown('no_classifier_overlay')
        return obj.native(at,asof,clock=clock,frame=frame)
    def query(self,q):
        op=q['op'];source=q['source_sha'];clock=q['clock']
        if op=='class_scores':
            obj=self.readouts.get((source,q['model_sha'],q['modality'],q['encoder']))
            if obj is None:return unknown('no_classifier_overlay')
            return obj.at(q['at'],q['asof'],clock=clock,frame=q.get('frame'),top=q.get('top'))
        if op in ('audio','video'):
            r,x=self.resolve_av(source,op,q['at'],q['asof'],clock)
            if x is None:return r
            if self.host is None:return dict(r,host_status='not_loaded')
            self.memory.put('selected',op,x)
            ans=self.host.ask(op,'selected',q.get('prompt','Video action:' if op=='video'else'Audio event:'))
            return dict(r,host=ans,interpretation='experimental recognition, not verified semantic fact')
        if not self.catalog or source not in self.catalog.sources:return unknown('unknown_source')
        kind,_,m=self.catalog.sources[source]
        if (clock,q.get('frame'))!=(m['clock'],m['frame']):return unknown('coordinate_or_clock_mismatch')
        if op=='direction_tracks':
            if kind!='direction':return unknown('absent_direction_observation')
            return self.catalog.direction[source].at(q['at'],q['asof'],frame=q['frame'],clock=clock)
        if op=='bearing':
            if kind!='bearing':return unknown('absent_bearing_observation')
            return self.catalog.bearing[source].at(q['at'],q['asof'],frame=q['frame'],clock=clock)
        if op=='acoustic':
            if kind!='acoustic':return unknown('absent_acoustic_observation')
            return self.catalog.acoustic[source].query(q['start'],q['end'],q['asof'])
        if op=='spatial':
            if kind!='spatial':return unknown('absent_calibrated_spatial_observation')
            n=self.catalog.native(source,'spatial',q['at'],q['asof'],clock=clock,frame=q['frame'])
            if n['status']!='observed':return n
            a=roi_stats(n['arrays'],n['metadata'],q['a']);b=roi_stats(n['arrays'],n['metadata'],q['b'])
            if a is None or b is None:return unknown('insufficient_measured_roi_depth')
            x=np.stack([a,b]);axis=q['axis'];pol=q['polarity']
            if type(axis)!=int or type(pol)!=int or axis not in (0,1) or pol not in (0,1):raise ValueError('axis 0=X or 1=Z; polarity 0=smaller or 1=larger')
            margin=float((x[1,(0,2)[axis]]-x[0,(0,2)[axis]])*(1-2*pol))
            r=dict(status='observed',source_sha=source,stream_id=n['stream_id'],feature_sha=sha(x),margin_m=margin,geometry_answer='first' if margin>0 else 'second' if margin<0 else 'tie',coordinate_frame='camera',regions='user-selected measured pixel regions; not recognized objects')
            cal=read(P/'spatial-calibration.json')
            if cal['adapter_sha']!=WEIGHTS['spatial']:raise ValueError('spatial calibration adapter mismatch')
            if abs(margin)<cal['minimum_margin_m']:r['status']='uncertain';return r
            if self.host is not None:
                self.memory.put('selected','spatial',x);h=self.host.spatial(['selected'],axis,pol,margin_limit=cal['margin_limit_m'])[0]
                if h['word']==r['geometry_answer']:r['host']=h;r['host_status']='geometry_consistent'
                else:r['host']=dict(status='unknown',reason='host_disagrees_with_measured_geometry');r['host_diagnostic']=h;r['host_status']='abstained'
            return r
        raise ValueError('unsupported operation')
    def inspect(self):
        out=dict(single_sources=[dict(source_sha=k[0],modality=k[1],interval_us=v[2]['interval_us'])for k,v in self.single.items()],catalog=self.catalog.inspect()if self.catalog else None)
        if self.readouts:out['readouts']=[obj.inspect() for obj in self.readouts.values()]
        return out

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='cmd',required=True)
    c=s.add_parser('bind');c.add_argument('root');c.add_argument('--single',action='append',default=[]);c.add_argument('--catalog');c.add_argument('--readout',action='append',default=[])
    c=s.add_parser('inspect');c.add_argument('root')
    c=s.add_parser('query');c.add_argument('root');c.add_argument('requests');c.add_argument('--weights');c.add_argument('--model',default=str(P/'text_model'))
    a=p.parse_args();t=time.perf_counter()
    if a.cmd=='bind':out=World.build(a.root,a.single,a.catalog,a.readout).inspect()
    elif a.cmd=='inspect':out=World(a.root).inspect()
    else:
        w=World(a.root);stats=w.attach(a.model,a.weights)if a.weights else None
        requests=read(a.requests);out=dict(model=stats,results=[w.query(q)for q in requests])
    out['wall_s']=time.perf_counter()-t;print(json.dumps(out,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
