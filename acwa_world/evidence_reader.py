"""Validated offline replay of native numeric sensor evidence (not new inference)."""
from pathlib import Path
import hashlib,json,zipfile
from types import MappingProxyType
import numpy as np
from .sensor_tokens import SPATIAL,FIELDS,FRAME_KEYS,AUDIO_TIMES,query_tokens

def sha256(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def require(condition,detail):
    if not condition:raise ValueError('Invalid sensory evidence: '+detail)

def valid_digest(value):
    return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)

class WorldEvidenceReader:
    """Validated read-only arrays; iterate chronological queries without re-decompression.
    A query exposes current observations/estimates and historical distinct-frame
    support, not hidden geometry. A trusted expected digest establishes file
    identity; structure checks alone do not establish real-world authenticity.
    The archive is loaded once in RAM; not a live streaming decoder.
    """
    def __init__(self,directory,*,expected_npz_sha256=None,expected_metadata_sha256=None,max_uncompressed_bytes=512*1024*1024):
        directory=Path(directory);path=directory/'sensor_tokens.npz';mp=directory/'sensor_tokens.json'
        self.npz_sha256=sha256(path);self.metadata_sha256=sha256(mp)
        if expected_npz_sha256 is not None:require(self.npz_sha256==expected_npz_sha256,'NPZ SHA256 differs from expected')
        if expected_metadata_sha256 is not None:require(self.metadata_sha256==expected_metadata_sha256,'metadata SHA256 differs from expected')
        md=json.loads(mp.read_text(encoding='utf-8'))
        require(md.get('schema')=='acwa.sensory-evidence.v1','unsupported schema')
        require(all(valid_digest(md.get(k)) for k in ('source_sha256','pose_sha256')),'invalid source provenance SHA256')
        require(md.get('voxel_size_m')==.05 and md.get('channels')==8 and md.get('sample_rate_hz')==16000 and md.get('samples_per_window')==8000,'unsupported units')
        require(tuple(md.get('frame_fields',()))==FRAME_KEYS and tuple(md.get('audio_fields',()))==FIELDS and tuple(md.get('audio_timing_fields',()))==AUDIO_TIMES,'unsupported field order')
        require(md.get('spatial_fields')=={k:{'dtype':d,'tail_shape':list(s)} for k,(d,s) in SPATIAL.items()},'spatial schema mismatch')
        require(md.get('frame_sha256_order')==['native_left','native_right','native_rgb'],'source hash order')
        require(isinstance(md.get('coordinate_frame'),str) and 'estimated' in md['coordinate_frame'].lower(),'coordinate provenance absent')
        q=md.get('queries');n=md.get('spatial_tokens')
        require(type(q) is int and q>0 and type(n) is int and n>=0 and md.get('npz_bytes')==path.stat().st_size,'bad metadata sizes')
        shapes={k:(np.dtype(d),(n,*s)) for k,(d,s) in SPATIAL.items()}
        shapes.update(offsets=(np.dtype('<i8'),(q+1,)),frame=(np.dtype('<i8'),(q,5)),frame_sha256=(np.dtype('u1'),(q,3,32)),
            audio_values=(np.dtype('<f8'),(q,8,26)),audio_valid=(np.dtype('?'),(q,8,26)),audio_timing=(np.dtype('<i8'),(q,5)),audio_sha256=(np.dtype('u1'),(q,32)))
        with zipfile.ZipFile(path) as z:
            entries=z.infolist()
            require(len(entries)==len(shapes) and set(x.filename for x in entries)=={k+'.npy' for k in shapes},'unexpected, missing or duplicate archive members')
            require(sum(x.file_size for x in entries)<=max_uncompressed_bytes,'archive exceeds memory limit')
        with np.load(path,allow_pickle=False) as archive:
            arrays={}
            for k,(dtype,shape) in shapes.items():
                a=archive[k];require(a.dtype==dtype and a.shape==shape,'shape/dtype '+k);a.setflags(write=False);arrays[k]=a
        self._arrays=MappingProxyType(arrays);self._metadata=md
        self._validate()
    @property
    def metadata(self):
        # Copy metadata so accidental caller edits do not change provenance.
        return json.loads(json.dumps(self._metadata))
    def _validate(self):
        a=self._arrays;md=self._metadata;off=a['offsets'];f=a['frame'];q=len(f);n=len(a['voxel_key'])
        require(off[0]==0 and off[-1]==n and np.all((off>=0)&(off<=n)) and np.all(np.diff(off)>=0),'invalid ragged offsets')
        require(np.all(f>=0) and np.all(np.diff(f[:,0])>0) and np.all(np.diff(f[:,1])>=0) and np.all(np.diff(f[:,3])>0) and np.all(np.diff(f[:,4])>=0),'nonmonotonic query/source indices')
        require(np.all(f[:,2]<=f[:,1]) and np.all(f[:,1]<=f[:,0]) and np.all(f[:,0]-f[:,1]<=100_000_000),'future or stale stereo/pose')
        require(np.all(a['frame_sha256'].any(axis=-1)),'absent frame hashes')
        xyz=a['xyz_m'];color=a['color_mean'];key=a['voxel_key'];count=a['sampled_ray_count'];rgb=a['rgb_projected_ray_count'];support=a['distinct_frame_support']
        require(np.isfinite(xyz).all() and np.isfinite(color).all() and np.all((color>=0)&(color<=255)),'invalid numeric spatial estimate')
        # Means must remain within their 5 cm voxel, tolerate roundoff on boundaries.
        lo=key.astype(np.float64)*.05
        require(np.all(xyz>=lo-1e-10) and np.all(xyz<=lo+.05+1e-10),'centroid outside voxel')
        require(np.all(count>0) and np.all((rgb>=0)&(rgb<=count)) and np.all(support>=1),'invalid ray/support counts')
        seen={}
        for i in range(q):
            s=slice(off[i],off[i+1]);keys=key[s];require(len(np.unique(keys,axis=0))==len(keys),'duplicate current voxel')
            for k,recorded in zip(keys,support[s]):
                k=tuple(k.tolist());seen[k]=seen.get(k,0)+1;require(seen[k]==recorded,'noncausal frame support')
        v=a['audio_values'];m=a['audio_valid'];t=a['audio_timing'];h=a['audio_sha256'];present=m.any(axis=(1,2))
        require(np.array_equal(m,np.isfinite(v)) and np.isnan(v[~m]).all(),'invalid feature mask')
        require(np.all(t[~present]==-1) and not h[~present].any(),'absent audio has timing or hash')
        require(np.all(m[present,:,:13]) and np.all(h[present].any(axis=1)),'incomplete physical audio descriptor')
        g=t[present];query=f[present,0]
        require(np.all(g>=0) and np.all(g[:,0]<=g[:,1]) and np.all(g[:,1]<=query) and np.all(g[:,3]-g[:,2]==8000) and np.all(query-g[:,1]==g[:,4]) and np.all(g[:,4]<=100_000_000) and np.all(g[:,1]-g[:,0]<=510_000_000),'noncausal audio window')
        require(np.all(np.diff(g[:,1])>=0) and np.all(np.diff(g[:,2])>=0),'nonmonotonic native audio samples')
        peaks=v[present,:,1];require(np.all((peaks>=0)&(peaks<=32768)) and np.all(peaks==np.floor(peaks)),'invalid PCM peak')
        require(int(m.any(axis=-1).sum())==md.get('channel_tokens_present'),'channel count metadata mismatch')
    def __len__(self):return len(self._arrays['frame'])
    def __getitem__(self,index):
        row=query_tokens(self._arrays,index);frame=row['frame']
        return MappingProxyType({**row,'query_ns':int(frame[0]),'stereo_ns':int(frame[1]),'pose_ns':int(frame[2]),
            'has_spatial':bool(len(row['xyz_m'])),'has_audio':bool(row['audio_valid'].any()),
            'coordinate_frame':self._metadata['coordinate_frame'],'source_sha256':self._metadata['source_sha256'],'pose_sha256':self._metadata['pose_sha256']})
    def __iter__(self):
        for index in range(len(self)):yield self[index]

def replay(directory,out,*,expected_npz_sha256=None,expected_metadata_sha256=None):
    """Replay one archive to a concise chronological JSONL and integrity report."""
    import time
    from .runtime import peak_kib
    start=time.perf_counter();reader=WorldEvidenceReader(directory,expected_npz_sha256=expected_npz_sha256,expected_metadata_sha256=expected_metadata_sha256)
    loaded=time.perf_counter();out=Path(out);out.mkdir(parents=True,exist_ok=False)
    cells=0;rays=0;rgb=0;channels=0;audio_frames=0
    first=reader[0]['query_ns'];last=first
    with (out/'observations.jsonl').open('w',encoding='utf-8') as dst:
        for obs in reader:
            current=len(obs['xyz_m']);r=int(obs['sampled_ray_count'].sum());c=int(obs['rgb_projected_ray_count'].sum());valid=obs['audio_valid'];ac=int(valid.any(axis=1).sum());last=obs['query_ns']
            cells+=current;rays+=r;rgb+=c;channels+=ac;audio_frames+=int(obs['has_audio'])
            rms=[float(x) if v else None for x,v in zip(obs['audio_values'][:,0],valid[:,0])]
            record={'query_ns':last,'elapsed_s':(last-first)/1e9,'stereo_ns':obs['stereo_ns'],'pose_ns':obs['pose_ns'],'current_spatial_tokens':current,'sampled_rays':r,'rgb_projected_rays':c,'revisited_current_voxels':int((obs['distinct_frame_support']>1).sum()),'audio_channel_tokens':ac,'audio_rms_dbfs':rms,'audio_timing':obs['audio_timing'].tolist(),'native_frame_hashes':[x.tobytes().hex() for x in obs['frame_sha256']]}
            dst.write(json.dumps(record,allow_nan=False)+'\n')
    report={'schema':'acwa.sensor-replay.v1','npz_sha256':reader.npz_sha256,'metadata_sha256':reader.metadata_sha256,'source_sha256':reader.metadata['source_sha256'],'pose_sha256':reader.metadata['pose_sha256'],'queries':len(reader),'elapsed_capture_s':(last-first)/1e9,'spatial_tokens':cells,'sampled_rays':rays,'rgb_projected_rays':rgb,'audio_channel_tokens':channels,'audio_queries':audio_frames,'load_validate_wall_s':loaded-start,'replay_total_wall_s':time.perf_counter()-start,'peak_kib':peak_kib(),'scope':'Read-only replay of previously computed actual numeric evidence, no new inference or accuracy claim'}
    (out/'replay-report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report
