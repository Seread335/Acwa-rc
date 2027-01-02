"""Relocatable, source-scoped catalog for verified AV and calibrated spatial memory.

The catalog references existing cache directories; it does not copy their arrays,
synchronize independent clocks, or produce new semantic predictions. Open a new
snapshot after any change to the underlying cache; do not modify a live snapshot.
"""
import argparse, hashlib, json, math, os, pathlib, re, sys, time
import numpy as np
P=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'direct-av'/'native'))
from acwa_native.store import digest

SCHEMA='acwa/perception-catalog/1'
AV_CLOCK='source-relative microseconds'
ARIA_CLOCK='Aria device nanoseconds'
MODALITIES=('video','audio','spatial')

def read(p):return json.loads(p.read_text())
def unknown(reason):return {'status':'unknown','reason':reason}
def child(root,rel):
    """Require a literal relative path inside root, no symlink traversal."""
    root=pathlib.Path(root).resolve();p=pathlib.Path(rel)
    if p.is_absolute() or not p.parts or any(x in ('..','.') for x in p.parts):
        raise ValueError('cache path must be relative and within parent')
    cur=root
    for part in p.parts:
        cur=cur/part
        if cur.is_symlink():raise ValueError('symlink cache paths unsupported')
    if not cur.exists():raise ValueError('missing cache path')
    return cur
def hexsha(s):
    if not isinstance(s,str) or not re.fullmatch('[0-9a-f]{64}',s):raise ValueError('invalid source identity')
    return s
def safe_tree(path):
    if not path.is_dir():raise ValueError('expected cache directory')
    for folder,ds,fs in os.walk(path,followlinks=False):
        for n in ds+fs:
            p=pathlib.Path(folder)/n
            if p.is_symlink() or not (p.is_dir() or p.is_file()):raise ValueError('unsupported cache file')
def checked_index(root):
    p=child(root,'index.json');ix=read(p)
    if ix['schema']!='acwa-evidence-index/0.1':raise ValueError('native index schema')
    for key,e in ix['entries'].items():
        hexsha(key)
        if key!=e['stream_id']:raise ValueError('stream identity mismatch')
        folder=child(root,e['provenance_path'])
        if not folder.is_dir():raise ValueError('invalid provenance store')
    return digest(p),ix

def declarations(root,av_paths,spatial_paths,aria_paths=(),acoustic_paths=(),bearing_paths=(),direction_paths=()):
    """Inspect only manifest structure and pin its identity; native arrays verified on open."""
    out=[];seen_paths=set();seen_sources=set()
    for kind,paths in [('av',av_paths),('spatial',spatial_paths),('aria',aria_paths),('acoustic',acoustic_paths),('bearing',bearing_paths),('direction',direction_paths)]:
        for rel in paths:
            path=child(root,rel); rel=str(path.relative_to(root))
            if any(path==x or path in x.parents or x in path.parents for x in seen_paths):
                raise ValueError('overlapping cache roots')
            seen_paths.add(path);safe_tree(path)
            if kind=='av':
                m=read(child(path,'session.json'))
                if m['schema']!='acwa/av-session/1':raise ValueError('AV session schema')
                indexes={}
                for e in m['sources']:
                    source=hexsha(e['source_sha']);sourcepath=child(path,e['path'])
                    indexroot=child(sourcepath,'evidence')
                    h,ix=checked_index(indexroot)
                    if {v['source_sha256'] for v in ix['entries'].values()}!={source}:raise ValueError('wrong AV native source')
                    indexes[e['path']]=h
                sources=[dict(source_sha=hexsha(e['source_sha']),clock=AV_CLOCK,frame=None,modalities=['video','audio'],records=2*e['windows']) for e in m['sources']]
                d=dict(kind=kind,path=rel,manifest_sha=digest(path/'session.json'),indexes=indexes,sources=sources)
            elif kind=='spatial':
                import spatial_session as sp
                base=child(path,'evidence');h,ix=checked_index(base);group={}
                for e in ix['entries'].values():
                    if e['modality']!='spatial' or e['encoder_id']!=sp.ENCODER:raise ValueError('unsupported spatial stream')
                    source=hexsha(e['source_sha256']);m=read(child(child(base,e['provenance_path']),'manifest.json'))['metadata']
                    if m['source_sha256']!=source or m['encoder_id']!=sp.ENCODER:raise ValueError('spatial identity mismatch')
                    if not m['clock'] or not m['frame']:raise ValueError('missing spatial coordinate/time domain')
                    entry=group.setdefault(source,dict(source_sha=source,clock=m['clock'],frame=m['frame'],modalities=['spatial'],records=0))
                    if (entry['clock'],entry['frame'])!=(m['clock'],m['frame']):raise ValueError('mixed source domains')
                    entry['records']+=1
                sources=list(group.values());d=dict(kind=kind,path=rel,manifest_sha=h,sources=sources)
            elif kind=='acoustic':
                import acoustic_session as ac
                m=read(child(path,'acoustic-session.json'));h,ix=checked_index(child(path,'evidence'))
                source=hexsha(m['source_sha'])
                if m['schema']!=ac.SCHEMA or m['clock']!=ac.CLOCK or m['frame'] is not None or h!=m['index_sha'] or set(ix['entries'])!={m['stream']} or ix['entries'][m['stream']]['source_sha256']!=source:raise ValueError('acoustic source/domain mismatch')
                sources=[dict(source_sha=source,clock=ac.CLOCK,frame=None,modalities=['audio'],records=1)]
                d=dict(kind=kind,path=rel,manifest_sha=digest(path/'acoustic-session.json'),index_sha=h,sources=sources)
            elif kind=='bearing':
                import bearing_session as be
                m=read(child(path,'bearing-session.json'));h,ix=checked_index(child(path,'evidence'))
                source=hexsha(m['source_sha'])
                if (m['schema']!=be.SCHEMA or m['clock']!=be.CLOCK or not isinstance(m['frame'],str)
                        or not m['frame'] or h!=m['index_sha'] or set(ix['entries'])!={m['stream']}):
                    raise ValueError('bearing source/domain mismatch')
                v=ix['entries'][m['stream']]
                if (v['source_sha256']!=source or v['modality']!='audio' or
                        v['encoder_id']!=be.ENCODER or v['tensor_key']!='raw_score_map' or
                        len(v['shape'])!=2 or v['shape'][1]!=len(be.ANGLES) or v['shape'][0]<1):
                    raise ValueError('bearing stream mismatch')
                sources=[dict(source_sha=source,clock=be.CLOCK,frame=m['frame'],modalities=['audio'],records=v['shape'][0])]
                d=dict(kind=kind,path=rel,manifest_sha=digest(path/'bearing-session.json'),index_sha=h,sources=sources)
            elif kind=='direction':
                import direction_session as ds
                m=read(child(path,'direction-session.json'))
                source=hexsha(m['source_sha'])
                native=child(path,'native/manifest.json')
                h=digest(native);md=read(native)['metadata']
                if (m['schema']!=ds.SCHEMA or m['clock']!=ds.CLOCK or not isinstance(m['frame'],str)
                        or not m['frame'] or h!=m['native_manifest_sha']
                        or md['source_sha256']!=source or md['encoder_id']!=ds.ENCODER
                        or md['frame']!=m['frame'] or md['clock']!=m['clock']
                        or md['record_count']!=m['records'] or m['records']<1):
                    raise ValueError('direction source/domain mismatch')
                sources=[dict(source_sha=source,clock=m['clock'],frame=m['frame'],modalities=['video'],records=m['records'])]
                d=dict(kind=kind,path=rel,manifest_sha=digest(path/'direction-session.json'),native_manifest_sha=h,sources=sources)
            else:
                import aria_session as ar
                m=read(child(path,'aria-session.json'))
                h,ix=checked_index(child(path,'evidence'))
                source=hexsha(m['source_sha'])
                if m['schema']!=ar.SCHEMA or m['clock']!=ar.CLOCK or m['frame']!=ar.FRAME or h!=m['index_sha'] or {v['source_sha256'] for v in ix['entries'].values()}!={source}:raise ValueError('Aria source/domain mismatch')
                sources=[dict(source_sha=source,clock=ar.CLOCK,frame=ar.FRAME,modalities=list(ar.MODS),records=sum(m['modality_counts'].values()))]
                d=dict(kind=kind,path=rel,manifest_sha=digest(path/'aria-session.json'),index_sha=h,sources=sources)
            if not sources:raise ValueError('empty source set')
            for src in sources:
                if src['source_sha'] in seen_sources:raise ValueError('duplicate recording identity; no implicit synchronization')
                seen_sources.add(src['source_sha'])
            out.append(d)
    if not out:raise ValueError('at least one cache required')
    return out

class Catalog:
    """Verified snapshot. Native arrays remain in their existing stores, not copied to catalog."""
    def __init__(self,root,expected=None):
        root=pathlib.Path(root).resolve();self.root=root
        f=root/'catalog.json'
        if expected is None:
            if f.is_symlink():raise ValueError('symlink catalog unsupported')
            expected=read(f)
        if expected['schema']!=SCHEMA:raise ValueError('catalog schema')
        entries=expected['caches']
        recomputed=declarations(root,[e['path'] for e in entries if e['kind']=='av'],[e['path'] for e in entries if e['kind']=='spatial'],[e['path'] for e in entries if e['kind']=='aria'],[e['path'] for e in entries if e['kind']=='acoustic'],[e['path'] for e in entries if e['kind']=='bearing'],[e['path'] for e in entries if e['kind']=='direction'])
        if recomputed!=entries:raise ValueError('catalog source/manifest fingerprint changed')
        self.entries=entries;self.sources={};self.av={};self.spatial={};self.aria={};self.acoustic={};self.bearing={};self.direction={}
        self.audit=[]
        for e in entries:
            path=child(root,e['path'])
            if e['kind']=='av':
                import session
                from acwa_native.index import NativeEvidenceIndex
                summary=session.inspect(path)
                # Verify every native stream, not only the pooled bridge arrays.
                m,mem=session.open_session(path)
                native_streams=0
                for row in m['sources']:
                    snap=NativeEvidenceIndex(path/row['path']/'evidence').snapshot(row['source_sha'])
                    native_streams+=len(snap.streams)
                self.av[e['path']]=(path,m,mem)
                self.audit.append(dict(kind='av',path=e['path'],records=summary['records'],native_streams=native_streams,original_present=summary['original_present'],memory_sha=summary['memory_sha']))
            elif e['kind']=='spatial':
                import spatial_session as sp
                count=0;points=0
                for src in e['sources']:
                    ix,snap=sp.open_spatial(path,src['source_sha'])
                    if len(snap.spatial_domains)!=src['records']:raise ValueError('spatial record count')
                    self.spatial[src['source_sha']]=(ix,snap)
                    count+=len(snap.streams);points+=sum(int(v.shape[1]) for _,v,*_ in snap.streams)
                    if set(snap.spatial_domains.values())!={(src['clock'],src['frame'])}:raise ValueError('spatial domain changed')
                self.audit.append(dict(kind='spatial',path=e['path'],records=count,native_points=points))
            elif e['kind']=='acoustic':
                import acoustic_session as ac
                session=ac.AcousticSession(path);summary=session.inspect();source=e['sources'][0]
                if summary['source_sha']!=source['source_sha']:raise ValueError('acoustic source mismatch')
                self.acoustic[source['source_sha']]=session
                self.audit.append(dict(kind='acoustic',path=e['path'],**summary))
            elif e['kind']=='bearing':
                import bearing_session as be
                session=be.BearingSession(path);summary=session.inspect();source=e['sources'][0]
                if (summary['source_sha'],summary['frame'],summary['clock'],summary['records'])!=(source['source_sha'],source['frame'],source['clock'],source['records']):
                    raise ValueError('bearing catalog mismatch')
                self.bearing[source['source_sha']]=session
                self.audit.append(dict(kind='bearing',path=e['path'],**summary))
            elif e['kind']=='direction':
                import direction_session as ds
                session=ds.DirectionSession(path);summary=session.inspect();source=e['sources'][0]
                if (summary['source_sha'],summary['frame'],summary['clock'],summary['records'])!=(source['source_sha'],source['frame'],source['clock'],source['records']):
                    raise ValueError('direction catalog mismatch')
                self.direction[source['source_sha']]=session
                self.audit.append(dict(kind='direction',path=e['path'],**summary))
            else:
                import aria_session as ar
                session=ar.AriaSession(path);summary=session.inspect();source=e['sources'][0]
                if summary['records']!=source['records'] or summary['source_sha']!=source['source_sha']:raise ValueError('Aria catalog mismatch')
                self.aria[source['source_sha']]=session
                self.audit.append(dict(kind='aria',path=e['path'],**summary))
            for src in e['sources']:self.sources[src['source_sha']]=(e['kind'],e['path'],src)
    @classmethod
    def build(cls,root,av=(),spatial=(),aria=(),acoustic=(),bearing=(),direction=()):
        root=pathlib.Path(root).resolve()
        f=root/'catalog.json'
        if f.exists() or f.is_symlink():raise FileExistsError('immutable catalog already exists')
        expected=dict(schema=SCHEMA,caches=declarations(root,av,spatial,aria,acoustic,bearing,direction))
        obj=cls(root,expected)
        # No arrays are written. Exclusive creation refuses a concurrent rebuild.
        with f.open('x') as handle:json.dump(expected,handle,indent=2)
        return obj
    def inspect(self):
        return dict(schema=SCHEMA,sources=[x[2] for x in self.sources.values()],verified=self.audit,records=sum(x[2]['records'] for x in self.sources.values()),catalog_bytes=(self.root/'catalog.json').stat().st_size,synchronization='none across source identities')
    def at(self,source,at,asof,*,clock,frame=None):
        out={m:unknown('absent_modality') for m in MODALITIES}
        if source not in self.sources:return {m:unknown('unknown_source') for m in MODALITIES}
        kind,path,meta=self.sources[source]
        if (clock,frame)!=(meta['clock'],meta['frame']):return {m:unknown('coordinate_or_clock_mismatch') for m in MODALITIES}
        if not all(isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) for x in (at,asof)):raise ValueError('invalid query time')
        if kind=='aria':return self.aria[source].at(at,asof)
        if kind=='acoustic':
            out['audio']=self.acoustic[source].at(at,asof);return out
        if kind=='bearing':
            out['audio']=self.bearing[source].at(at,asof,frame=frame,clock=clock);return out
        if kind=='direction':
            out['video']=self.direction[source].at(at,asof,frame=frame,clock=clock);return out
        if kind=='av':
            if type(at)!=int or type(asof)!=int:raise ValueError('AV clock requires integer microseconds')
            _,_,mem=self.av[path]
            for mod in ('video','audio'):
                matches=[(k,r) for k,r in mem.manifest['records'].items() if r['modality']==mod and r['source_sha']==source and r['interval_us'][0]<=at<r['interval_us'][1]]
                if not matches:out[mod]=unknown('missing_observation')
                else:
                    if len(matches)!=1:raise ValueError('ambiguous observation')
                    k,r=matches[0]
                    if r['available_after_us']>asof:out[mod]=unknown('not_yet_observed')
                    else:out[mod]=dict(status='observed',key=k,interval_us=r['interval_us'],sha=hashlib.sha256(np.ascontiguousarray(mem.get(k,mod)).tobytes()).hexdigest())
        else:
            ix,snap=self.spatial[source]
            # Exact measured instant only; no nearest-frame or future evidence substitution.
            rows=[(st,sp,avail) for st,_,sp,avail in snap.streams if float(sp[0,0])==at]
            if not rows:out['spatial']=unknown('missing_observation')
            elif len(rows)!=1:raise ValueError('ambiguous spatial observation')
            else:
                st,sp,avail=rows[0]
                if float(avail[0])>asof:out['spatial']=unknown('not_yet_observed')
                else:
                    arrays,m=ix.exact_bundle(st.stream_id)
                    out['spatial']=dict(status='observed',key=st.stream_id,depth_s=at,available_after_s=float(avail[0]),hashes={k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in arrays.items()},source_image_sha256=m['source_image_sha256'])
        return out
    def native(self,source,modality,at,asof,*,clock,frame=None):
        """Read the original encoder-native numeric bundle after source-time gating.

        Returned arrays are read-only cache-backed values. No model alignment,
        conversion to text, additional compression or new array file is made.
        """
        if modality not in MODALITIES:raise ValueError('unknown modality')
        selected=self.at(source,at,asof,clock=clock,frame=frame)[modality]
        if selected['status']!='observed':return selected
        kind,path,_=self.sources[source]
        if kind=='aria':return self.aria[source].native(modality,at,asof)
        if kind=='acoustic':return self.acoustic[source].native(at,asof)
        if kind=='bearing':return self.bearing[source].native(at,asof,frame=frame,clock=clock)
        if kind=='direction':return self.direction[source].native(at,asof,frame=frame,clock=clock)
        if kind=='av':
            from acwa_native.index import NativeEvidenceIndex
            base,_,mem=self.av[path];record=mem.manifest['records'][selected['key']]
            entry=next(e for e in self.entries if e['path']==path)
            ixroot=child(child(base,record['cache_path']),'evidence')
            if digest(ixroot/'index.json')!=entry['indexes'][record['cache_path']]:raise ValueError('native index changed')
            ix=NativeEvidenceIndex(ixroot);key=record['native_stream']
        else:
            ix,_=self.spatial[source];key=selected['key']
        arrays,metadata=ix.exact_bundle(key)
        if metadata['source_sha256']!=source or ix.entries[key]['modality']!=modality:raise ValueError('native source/type mismatch')
        return dict(status='observed',observation=selected,stream_id=key,encoder_id=metadata['encoder_id'],metadata=metadata,arrays=arrays)
    def model_features(self,relative):
        """Open a verified, explicitly linked same-source model-feature cache."""
        from aria_features import LinkedAriaFeatures
        return LinkedAriaFeatures(self,relative)
    def project(self,source,request):
        if source not in self.sources:return dict(unknown('unknown_source'),depths={},keys=[])
        kind,_,meta=self.sources[source]
        if kind!='spatial':return dict(unknown('unsupported_projection_for_source' if kind=='aria' else 'absent_modality'),depths={},keys=[])
        if (request.get('clock'),request.get('frame'))!=(meta['clock'],meta['frame']):return dict(unknown('coordinate_or_clock_mismatch'),depths={},keys=[])
        import spatial_session as sp
        return sp.historical(self.spatial[source][1],source,**request)
    def search(self,queries,models,top=3):
        """Independent per-recording AV matches, not a combined timeline."""
        if not self.av:return []
        import session
        # Search reopens its native session; enforce the original manifest fingerprint.
        current=declarations(self.root,[e["path"] for e in self.entries if e["kind"]=="av"],[e["path"] for e in self.entries if e["kind"]=="spatial"],[e["path"] for e in self.entries if e["kind"]=="aria"],[e["path"] for e in self.entries if e["kind"]=="acoustic"],[e["path"] for e in self.entries if e["kind"]=="bearing"],[e["path"] for e in self.entries if e["kind"]=="direction"])
        if current!=self.entries:raise ValueError("catalog source/manifest fingerprint changed")
        rows=[]
        for path,_,_ in self.av.values():rows.extend(session.search(path,queries,models,top))
        return rows

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    for name in ('build','inspect','at','project','search'):
        c=sub.add_parser(name);c.add_argument('root')
        if name=='build':
            c.add_argument('--av',action='append',default=[]);c.add_argument('--spatial',action='append',default=[]);c.add_argument('--aria',action='append',default=[]);c.add_argument('--acoustic',action='append',default=[]);c.add_argument('--bearing',action='append',default=[]);c.add_argument('--direction',action='append',default=[])
        elif name=='at':
            c.add_argument('source_sha');c.add_argument('at');c.add_argument('asof');c.add_argument('--clock',required=True);c.add_argument('--frame')
        elif name=='project':
            c.add_argument('source_sha');c.add_argument('request');c.add_argument('output')
        elif name=='search':
            c.add_argument('queries',nargs='+');c.add_argument('--xclip-dir',default=str(P/'models/xclip'));c.add_argument('--clap-dir',default=str(P/'models/xxs'));c.add_argument('--readout-dir');c.add_argument('--top',type=int,default=3)
    args=p.parse_args();cat=Catalog.build(args.root,args.av,args.spatial,args.aria,args.acoustic,args.bearing,args.direction) if args.cmd=='build' else Catalog(args.root)
    if args.cmd in ('build','inspect'):r=cat.inspect()
    elif args.cmd=='at':
        cast=int if args.clock in (AV_CLOCK,ARIA_CLOCK) else float;r=cat.at(args.source_sha,cast(args.at),cast(args.asof),clock=args.clock,frame=args.frame)
    elif args.cmd=='project':
        r=cat.project(args.source_sha,read(pathlib.Path(args.request)))
        np.savez(args.output,**r.pop('depths'),**({'support':r.pop('support')} if 'support' in r else {}))
    elif not cat.av:r=dict(queries=[],status='unknown',reason='absent_av_modality')
    else:
        if args.readout_dir:
            from query_readout import load
            base=pathlib.Path(args.readout_dir);models,ls=load(base/'xclip',base/'clap')
        else:
            from fast_av_timeline import load
            models,ls=load(args.xclip_dir,args.clap_dir)
        r=dict(queries=cat.search(args.queries,models,args.top),load_s=ls)
    print(json.dumps(r,indent=2))
if __name__=='__main__':main()
