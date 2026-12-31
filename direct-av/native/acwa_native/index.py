"""Immutable native evidence index. Time lookup is not causal proof or semantic inference."""
from dataclasses import dataclass
import pathlib,json,hashlib,math,shutil
import numpy as np
from .store import NativeTokenStore,digest

@dataclass(frozen=True)
class Stream:
    stream_id:str
    source_sha256:str
    encoder_id:str
    manifest_sha256:str
    modality:str
    tensor_key:str
    native_dtype:str
    shape:tuple
    time_mapping:str
    # source timeline visibility, NOT actual runtime clock latency
    available_after_s:float
    provenance_path:str

@dataclass(frozen=True)
class Selection:
    stream:Stream
    indices:np.ndarray
    spans:np.ndarray
    # raw exact values; uint16 carries BF16 bits, not integer semantics
    values:np.ndarray

class NativeEvidenceIndex:
    """Supports arbitrary encoder-native arrays + explicit row-to-time mapping.
    A model may attend across the entire record, so time spans do not imply causality.
    """
    def __init__(self,root):
        self.root=pathlib.Path(root).resolve();self.root.mkdir(parents=True,exist_ok=True)
        self.catalog=self.root/'index.json';self.entries={};self._cache={}
        if self.catalog.exists():
            data=json.loads(self.catalog.read_text());assert data['schema']=='acwa-evidence-index/0.1'
            self.entries=data['entries']
    def _persist(self):
        t=self.catalog.with_suffix('.tmp');t.write_text(json.dumps(dict(schema='acwa-evidence-index/0.1',entries=self.entries),indent=2));t.replace(self.catalog)
    def register(self,path,*,modality,tensor_key,native_dtype,spans,available_after_s,flatten_axes=1,time_mapping='explicit aligned approximate support',per_row_available_after=None,copy=False):
        path=pathlib.Path(path).resolve();mf=path/'manifest.json';manifest=json.loads(mf.read_text());mh=digest(mf)
        meta=manifest['metadata'];source=meta['source_sha256'];enc=meta['encoder_id']
        if len(source)!=64 or not enc or not modality or not native_dtype:raise ValueError('missing native provenance')
        arrays,_,_=NativeTokenStore(path).load(source,enc);a=arrays[tensor_key]
        if flatten_axes<1 or flatten_axes>a.ndim:raise ValueError('invalid flattened native token axes')
        rowcount=int(np.prod(a.shape[:flatten_axes]));spans=np.asarray(spans,dtype=np.float64)
        if spans.shape!=(rowcount,2) or not np.isfinite(spans).all() or (spans[:,1]<spans[:,0]).any():raise ValueError('invalid time support shape')
        if not math.isfinite(available_after_s) or available_after_s<float(spans[:,1].max()):raise ValueError('context availability must cover all source supports')
        avail=np.full(rowcount,available_after_s,dtype=np.float64) if per_row_available_after is None else np.asarray(per_row_available_after,dtype=np.float64)
        if avail.shape!=(rowcount,) or not np.isfinite(avail).all() or (avail<spans[:,1]).any() or (avail>available_after_s).any():raise ValueError('invalid causal availability')
        # Identity includes immutable source and exact arrays plus timing mapping. No cross-model alignment implied.
        key=hashlib.sha256((mh+'|'+tensor_key+'|'+modality+'|'+native_dtype+'|'+time_mapping+'|'+str(flatten_axes)).encode()+spans.tobytes()+avail.tobytes()).hexdigest()
        if copy:
            dest=self.root/'stores'/mh
            if not dest.exists():shutil.copytree(path,dest)
            path=dest;assert digest(path/'manifest.json')==mh;NativeTokenStore(path).load(source,enc)
        folder=self.root/'maps';folder.mkdir(exist_ok=True);np.save(folder/(key+'-span.npy'),spans,allow_pickle=False);np.save(folder/(key+'-avail.npy'),avail,allow_pickle=False)
        entry=dict(stream_id=key,source_sha256=source,encoder_id=enc,manifest_sha256=mh,modality=modality,tensor_key=tensor_key,native_dtype=native_dtype,shape=list(a.shape),time_mapping=time_mapping,available_after_s=float(available_after_s),provenance_path=str(path.relative_to(self.root)) if copy else str(path),flatten_axes=flatten_axes,span_sha256=digest(folder/(key+'-span.npy')),avail_sha256=digest(folder/(key+'-avail.npy')))
        self.entries[key]=entry;self._cache.pop(key,None);self._persist();return key
    def _open(self,key,verified=None):
        e=self.entries[key];path=pathlib.Path(e['provenance_path']);path=path if path.is_absolute() else self.root/path;mf=path/'manifest.json'
        if digest(mf)!=e['manifest_sha256']:raise ValueError('observation manifest changed')
        mp=self.root/'maps';sf=mp/(key+'-span.npy');af=mp/(key+'-avail.npy')
        if digest(sf)!=e['span_sha256'] or digest(af)!=e['avail_sha256']:raise ValueError('time map changed')
        cache_key=(str(path),e['manifest_sha256'])
        if verified is not None and cache_key in verified:arrays=verified[cache_key]
        else:
            arrays,_,_=NativeTokenStore(path).load(e['source_sha256'],e['encoder_id'])
            if verified is not None:verified[cache_key]=arrays
        a=arrays[e['tensor_key']]
        if list(a.shape)!=e['shape']:raise ValueError('native tensor shape changed')
        v=a.reshape((-1,)+a.shape[e['flatten_axes']:]);v.flags.writeable=False
        spans=np.load(sf,allow_pickle=False,mmap_mode='r');avail=np.load(af,allow_pickle=False,mmap_mode='r')
        st=Stream(**{k:(tuple(e[k]) if k=='shape' else e[k]) for k in Stream.__dataclass_fields__})
        return st,v,spans,avail
    def snapshot(self,source_sha256=None):
        """Verify all selected stores. Immutable read snapshot for repeated queries.
        For mutable/untrusted directories, obtain a new snapshot on each access for integrity recheck.
        """
        verified={}
        return EvidenceSnapshot(tuple(self._open(k,verified) for k,e in self.entries.items() if source_sha256 is None or e['source_sha256']==source_sha256))
    def exact_bundle(self,key):
        e=self.entries[key];self._open(key);p=pathlib.Path(e['provenance_path']);p=p if p.is_absolute() else self.root/p;arr,meta,_=NativeTokenStore(p).load(e['source_sha256'],e['encoder_id'])
        for a in arr.values():a.flags.writeable=False
        return arr,meta

class EvidenceSnapshot:
    def __init__(self,streams):
        self.streams=streams;self.by_source={}
        for row in streams:self.by_source.setdefault(row[0].source_sha256,[]).append(row)
    def query(self,source_sha256,start_s,end_s,as_of_s,*,modality=None,encoder_id=None):
        if not all(map(math.isfinite,[start_s,end_s,as_of_s])) or end_s<=start_s:raise ValueError('invalid source time query')
        matches=[]
        for st,v,sp,avail in self.by_source.get(source_sha256,()):
            if st.source_sha256!=source_sha256 or modality is not None and st.modality!=modality or encoder_id is not None and st.encoder_id!=encoder_id:continue
            # Inclusive observed support intervals intersect [start,end); point support permitted.
            ix=np.flatnonzero((sp[:,0]<end_s)&(sp[:,1]>=start_s)&(avail<=as_of_s))
            if ix.size:
                val=v[ix];val.flags.writeable=False;indices=ix.copy();indices.flags.writeable=False;ps=np.asarray(sp[ix]);ps.flags.writeable=False
                matches.append(Selection(st,indices,ps,val))
        return matches
    def records(self,source_sha256,as_of_s):
        return tuple(st for st,_,__,av in self.by_source.get(source_sha256,()) if st.source_sha256==source_sha256 and bool(np.any(av<=as_of_s)))
