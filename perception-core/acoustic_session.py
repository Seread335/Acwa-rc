"""Offline physical acoustic memory; mono PCM16, original rate, no ASR."""
import argparse, hashlib, json, pathlib, sys, tempfile
import numpy as np
P=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'direct-av'/'native'))
from acwa_native.store import NativeTokenStore,digest
from acwa_native.index import NativeEvidenceIndex

SCHEMA='acwa/acoustic-session/1'
CLOCK='source-relative microseconds'
ENCODER='Praat autocorrelation 60-600Hz; ACWA physical grid/1'
def unknown(reason):return dict(status='unknown',reason=reason)
def extract(path):
    import soundfile as sf
    import parselmouth
    info=sf.info(path)
    if info.subtype!='PCM_16' or info.channels!=1:raise ValueError('mono PCM16 required')
    x,sr=sf.read(path,dtype='int16'); w=x.astype(np.float64)/32768.
    if len(x)<sr//10:raise ValueError('at least 100ms audio required')
    p=parselmouth.Sound(w,sampling_frequency=sr).to_pitch_ac(time_step=.01,pitch_floor=60.,pitch_ceiling=600.)
    t=p.xs(); f=p.selected_array['frequency'].copy()
    duration_us=(len(x)*1000000+sr-1)//sr
    us=np.arange(0,duration_us,10000,dtype=np.int64); g=us/1e6
    ix=np.clip(np.searchsorted(t,g),0,len(t)-1);left=np.maximum(ix-1,0)
    ix=np.where(abs(t[left]-g)<abs(t[ix]-g),left,ix)
    pitch=f[ix].copy();pitch[(g<t[0]-.005)|(g>t[-1]+.005)]=0
    rms=[]
    for u in us:
        j=int(round(int(u)*sr/1e6));k=int(round(.01*sr));z=w[max(0,j-k):min(len(w),j+k)]
        rms.append(20*np.log10(max(float(np.sqrt(np.mean(z*z))),1e-10)))
    return dict(pcm=x,praat_s=t,praat_hz=f,grid_us=us,pitch_hz=pitch,rms_dbfs=np.array(rms)),dict(sample_rate=sr,duration_us=duration_us,pcm_sha256=hashlib.sha256(x.astype('<i2').tobytes()).hexdigest())
def summarize(a,meta,start,end,asof):
    if any(type(x)!=int for x in (start,end,asof)) or end<=start:raise ValueError('integer microseconds, end > start')
    if asof<meta['duration_us']:return unknown('not_yet_observed')
    if start<0 or end>meta['duration_us']:return unknown('outside_recording')
    mask=(a['grid_us']>=start)&(a['grid_us']<end)
    if not mask.any():return unknown('missing_observation')
    f=a['pitch_hz'][mask];r=a['rms_dbfs'][mask];v=f[f>0]
    return dict(status='observed',interval_us=[start,end],frames=int(len(f)),voiced_frames=int(len(v)),median_hz=float(np.median(v)) if len(v) else None,min_hz=float(v.min()) if len(v) else None,max_hz=float(v.max()) if len(v) else None,pitch_status='observed' if len(v) else 'unknown',energy_dbfs=float(10*np.log10(np.mean(10**(r/10)))))
def ingest(path,root):
    path=pathlib.Path(path);root=pathlib.Path(root);root.mkdir(exist_ok=False,parents=True)
    h=digest(path);a,m=extract(path)
    if digest(path)!=h:raise ValueError('recording changed during ingest')
    meta=dict(m,source_sha256=h,encoder_id=ENCODER,clock=CLOCK,frame=None,availability='entire recording; offline')
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        NativeTokenStore(tmp).write(a,meta)
        ix=NativeEvidenceIndex(root/'evidence')
        g=a['grid_us']/1e6
        key=ix.register(tmp,modality='audio',tensor_key='pitch_hz',native_dtype='float64 Hz',spans=np.stack([g,g],axis=1),available_after_s=m['duration_us']/1e6,time_mapping='10ms source grid; offline entire recording',copy=True)
    out=dict(schema=SCHEMA,source_sha=h,clock=CLOCK,frame=None,stream=key,duration_us=m['duration_us'],index_sha=digest(root/'evidence/index.json'))
    (root/'acoustic-session.json').write_text(json.dumps(out,indent=2));return out
class AcousticSession:
    def __init__(self,root):
        self.root=pathlib.Path(root);m=json.loads((self.root/'acoustic-session.json').read_text());self.manifest=m
        if m['schema']!=SCHEMA or m['clock']!=CLOCK or m['frame'] is not None or digest(self.root/'evidence/index.json')!=m['index_sha']:raise ValueError('invalid acoustic manifest')
        ix=NativeEvidenceIndex(self.root/'evidence')
        if set(ix.entries)!={m['stream']}:raise ValueError('invalid stream set')
        entry=ix.entries[m['stream']]
        if entry['modality']!='audio' or entry['encoder_id']!=ENCODER or entry['source_sha256']!=m['source_sha']:raise ValueError('source/type mismatch')
        self.arrays,self.metadata=ix.exact_bundle(m['stream'])
        if self.metadata['clock']!=CLOCK or self.metadata['duration_us']!=m['duration_us']:raise ValueError('time domain mismatch')
    def query(self,start,end,asof):return summarize(self.arrays,self.metadata,start,end,asof)
    def at(self,at,asof):
        if type(at)!=int or type(asof)!=int:raise ValueError('integer microseconds required')
        if at<0 or at>=self.manifest['duration_us']:return unknown('outside_recording')
        lo=at//10000*10000
        return self.query(lo,min(lo+10000,self.manifest['duration_us']),asof)
    def native(self,at,asof):
        r=self.at(at,asof)
        if r['status']!='observed':return r
        return dict(status='observed',observation=r,stream_id=self.manifest['stream'],encoder_id=ENCODER,metadata=self.metadata,arrays=self.arrays)
    def inspect(self):
        return dict(source_sha=self.manifest['source_sha'],records=1,frames=len(self.arrays['grid_us']),sample_rate=self.metadata['sample_rate'],samples=len(self.arrays['pcm']),duration_us=self.metadata['duration_us'],native_bytes=sum(a.nbytes for a in self.arrays.values()))
def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='cmd',required=True)
    c=s.add_parser('ingest');c.add_argument('input');c.add_argument('cache')
    c=s.add_parser('inspect');c.add_argument('cache')
    c=s.add_parser('query');c.add_argument('cache');c.add_argument('start',type=int);c.add_argument('end',type=int);c.add_argument('asof',type=int)
    a=p.parse_args()
    o=ingest(a.input,a.cache) if a.cmd=='ingest' else AcousticSession(a.cache).inspect() if a.cmd=='inspect' else AcousticSession(a.cache).query(a.start,a.end,a.asof)
    print(json.dumps(o,indent=2))
if __name__=='__main__':main()
