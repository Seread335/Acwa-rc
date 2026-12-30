"""Causal physical waveform/feature streaming for the frozen annotation heads.

No ASR, synthetic padding, resampling, inferred audio, or automatic cross-domain transfer.
"""
from collections import deque
from contextlib import ExitStack,contextmanager
from pathlib import Path
import hashlib,json,time,os,tempfile,wave,zipfile
import numpy as np
from .audio_events import FS,N,HOP,FFT,HIST,QUERY,EARLY,TASKS,AudioEventModel,melbank,sha
from .runtime import peak_kib
from .state import WorldState

FEATURES=('start_sample','end_sample','logmel','stereo_logratio','logrms','flux')

class PCMTokenStream:
    """Continuous real signed16 stereo 24kHz chunks; no samples inserted.
    Retains only incomplete STFT overlap and previous spectral normalization.
    """
    def __init__(self):
        self.buffer=np.empty((0,2),np.int16);self.next_start=0;self.received=0
        self.bank=melbank();self.hann=np.hanning(N)[None,:,None];self.prev=None
        self.max_residual=0;self.max_input_chunk=0;self.max_combined=0;self.frames=0
    def feed(self,pcm):
        if pcm.ndim!=2 or pcm.shape[1]!=2 or pcm.dtype!=np.int16 or len(pcm)==0:raise ValueError('actual 24kHz stereo signed16 PCM chunk required')
        self.received+=len(pcm);self.max_input_chunk=max(self.max_input_chunk,len(pcm))
        x=np.concatenate((self.buffer,pcm),axis=0);self.max_combined=max(self.max_combined,len(x))
        ix=np.arange(0,len(x)-N+1,HOP,dtype=np.int64)
        if not len(ix):
            self.buffer=x;self.max_residual=max(self.max_residual,len(x));return None
        y=x[ix[:,None]+np.arange(N)[None,:]].astype(float)/32768
        power=abs(np.fft.rfft(y*self.hann,n=FFT,axis=1))**2
        melpow=np.einsum('nfc,fm->nmc',power,self.bank)
        log=np.log1p(melpow.mean(2)).astype(np.float32)
        rat=np.log((melpow[:,:,0]+1e-8)/(melpow[:,:,1]+1e-8)).astype(np.float32)
        rms=np.log(np.sqrt(np.mean(y*y,axis=(1,2)))+1e-8).astype(np.float32)
        norm=power.mean(2);norm/=norm.sum(1,keepdims=True)+1e-12
        diff=np.empty(len(norm));diff[1:]=np.linalg.norm(np.diff(norm,axis=0),axis=1)
        diff[0]=np.nan if self.prev is None else np.linalg.norm(norm[0]-self.prev);self.prev=norm[-1].copy()
        indices=ix+self.next_start
        advance=int(len(ix)*HOP);self.buffer=x[advance:].copy();self.next_start+=advance
        self.frames+=len(ix);self.max_residual=max(self.max_residual,len(self.buffer));assert len(self.buffer)<N
        assert int(indices[-1]+N)<=self.received
        return dict(start_sample=indices,end_sample=indices+N,logmel=log,stereo_logratio=rat,logrms=rms,flux=diff.astype(np.float32))

class AudioEventSession:
    """Feed contiguous source feature rows. Query at specified causal sample time.
    Keeps only 98 source STFT frames, never stores inferred labels as evidence.
    """
    def __init__(self,mode='linear',source_sha256=None,source_kind='previously_extracted_native_features'):
        if not isinstance(source_sha256,str) or len(source_sha256)!=64 or any(c not in '0123456789abcdef' for c in source_sha256):raise ValueError('actual source SHA-256 required')
        self.model=AudioEventModel(mode);self.mode=mode;self.source_sha256=source_sha256;self.source_kind=source_kind
        self.ring=deque(maxlen=98);self.next_start=0;self.max_ring=0;self.last_query=None;self.state=WorldState('native_audio_annotation_event')
    def push(self,start,end,logmel,ratio,rms,flux):
        if not isinstance(start,(int,np.integer)) or not isinstance(end,(int,np.integer)) or int(start)!=self.next_start or int(end)!=int(start)+N:
            raise ValueError('noncontiguous native feature timestamps')
        logmel=np.asarray(logmel);ratio=np.asarray(ratio)
        if logmel.shape!=(64,) or ratio.shape!=(64,) or logmel.dtype!=np.float32 or ratio.dtype!=np.float32 or not np.isfinite(logmel).all() or not np.isfinite(ratio).all() or not np.isfinite(rms):
            raise ValueError('invalid native features')
        if (self.next_start==0 and not np.isnan(flux)) or (self.next_start>0 and not np.isfinite(flux)):raise ValueError('invalid native flux')
        self.ring.append((int(start),int(end),logmel.copy(),ratio.copy(),np.float32(rms),np.float32(flux)))
        self.next_start+=HOP;self.max_ring=max(self.max_ring,len(self.ring))
    def push_batch(self,b):
        for r in zip(*(b[k] for k in FEATURES)):self.push(*r)
    def query(self,t):
        if not isinstance(t,(int,np.integer)) or t%QUERY or t<HIST or self.last_query is not None and t<=self.last_query:raise ValueError('query must be monotonic and aligned to complete 1 second')
        if len(self.ring)!=98 or self.ring[0][0]!=t-HIST or self.ring[-1][1]>t or self.ring[-1][1]+HOP<=t:
            raise ValueError('missing complete causal 98-token history or future tokens present')
        r=list(self.ring);mel=np.stack([q[2] for q in r]);delta=np.maximum(mel[1:]-mel[:-1],0)
        ratio=np.stack([q[3] for q in r[1:]]);rms=np.array([q[4] for q in r[1:]],np.float32);flux=np.array([q[5] for q in r[1:]],np.float32)
        x=np.concatenate([mel[1:],ratio,rms[:,None],flux[:,None],delta],1)
        if x.shape!=(97,194) or not np.isfinite(x).all() or sum(q[1]<=t-12000 for q in r[1:])!=EARLY:raise ValueError('invalid causal history')
        p=self.model.predict(x[None])[0];self.last_query=int(t)
        scene=dict(query_sample=int(t),history_start_sample=int(t-HIST),query_s=float(t/FS),onset_probability=float(p[0]),annotation_activity_probability=float(p[1]),task_names=list(TASKS),source_sha256=self.source_sha256,mode=self.mode,source_kind=self.source_kind,model_params=self.model.params,uncertainty='experimental annotation probabilities; absence of annotation is not silence; activity target is 0.25s before query; no speech transcription, class, source location or overlap count')
        return p,self.state.step(float(t/FS),[],scene_update={'audio_annotation_event':scene},scene_summary=scene)

class PCMEventSession:
    """Partition arbitrary-sized actual PCM chunks at query boundaries.
    An inference is yielded only after the real clock reached the query.
    """
    def __init__(self,mode,source_sha256,stop_query=None):
        self.tokenizer=PCMTokenStream();self.head=AudioEventSession(mode,source_sha256,'native_pcm_waveform');self.received=0;self.next_query=HIST;self.stop_query=stop_query
    def feed(self,pcm):
        if pcm.ndim!=2 or pcm.shape[1]!=2 or pcm.dtype!=np.int16 or not len(pcm):raise ValueError('actual PCM chunk required')
        off=0
        while off<len(pcm):
            # Work up to actual query boundary (or at most 0.1 second).
            n=min(len(pcm)-off,QUERY,self.next_query-self.received)
            if n<=0:raise RuntimeError('audio query cursor corruption')
            b=self.tokenizer.feed(pcm[off:off+n]);self.received+=n;off+=n
            if b is not None:self.head.push_batch(b)
            if self.received==self.next_query:
                if self.stop_query is None or self.next_query<=self.stop_query:
                    p,s=self.head.query(self.next_query);yield self.next_query,p,s
                self.next_query+=QUERY

@contextmanager
def feature_rows(path):
    """Read actual compressed NPY planes in row order; no full archive buffers."""
    with zipfile.ZipFile(path) as z,ExitStack() as stack:
        fs=[];shapes=[];dtypes=[]
        for k in FEATURES:
            f=stack.enter_context(z.open(k+'.npy'))
            version=np.lib.format.read_magic(f)
            if version==(1,0):sh,fo,dt=np.lib.format.read_array_header_1_0(f)
            elif version==(2,0):sh,fo,dt=np.lib.format.read_array_header_2_0(f)
            else:raise ValueError('unsupported feature NPY version')
            if fo:raise ValueError('feature archive must be C-order')
            fs.append(f);shapes.append(sh);dtypes.append(dt)
        n=shapes[0][0]
        if n<98 or shapes!=[(n,),(n,),(n,64),(n,64),(n,),(n,)] or any(d!=np.dtype('<i8') for d in dtypes[:2]) or any(d!=np.dtype('<f4') for d in dtypes[2:]):raise ValueError('invalid actual feature archive shape/schema')
        def rows():
            for i in range(n):
                r=[]
                for f,sh,dt in zip(fs,shapes,dtypes):
                    count=int(np.prod(sh[1:])) if len(sh)>1 else 1
                    b=f.read(count*dt.itemsize)
                    if len(b)!=count*dt.itemsize:raise ValueError('truncated actual feature archive')
                    a=np.frombuffer(b,dtype=dt);r.append(a if len(sh)>1 else a[0])
                yield r
            if any(f.read(1) for f in fs):raise ValueError('unexpected trailing feature bytes')
        yield n,rows()

def run(out,features=None,wav_path=None,mode='linear',expected_sha=None,limit=None):
    if (features is None)==(wav_path is None):raise ValueError('exactly one feature archive or PCM WAV required')
    if limit is not None and limit<1:raise ValueError('limit must be positive')
    p=Path(features or wav_path);out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):raise FileExistsError('stream output must be new or empty')
    start=time.perf_counter();cpu=time.process_time();source_sha=sha(p)
    if expected_sha and source_sha!=expected_sha:raise ValueError('source file hash mismatch')
    kind='native_pcm_waveform' if wav_path else 'previously_extracted_native_features'
    scores=[];rows=[];times=[];diagnostics={}
    def save(t,v,s):times.append(t);scores.append(v);rows.append(s)
    if wav_path:
        with wave.open(str(p),'rb') as w:
            if (w.getframerate(),w.getnchannels(),w.getsampwidth(),w.getcomptype())!=(FS,2,2,'NONE'):raise ValueError('expected real 24kHz stereo PCM WAV')
            total=w.getnframes();end=((total-N)//HOP)*HOP+N if total>=N else 0
            stop=(end//QUERY)*QUERY
            if limit is not None:stop=min(stop,HIST+(limit-1)*QUERY)
            session=PCMEventSession(mode,source_sha,stop)
            # Decode bounded physical chunks, no samples manufactured. Read entire
            # original WAV after last requested query only for integrity if limited.
            seen=0;h=hashlib.sha256()
            while seen<total:
                b=w.readframes(min(QUERY,total-seen))
                if not b or len(b)%4:raise ValueError('truncated native WAV')
                x=np.frombuffer(b,dtype='<i2').reshape(-1,2);seen+=len(x);h.update(b)
                if session.received<stop:
                    remain=min(len(x),stop-session.received)
                    for t,v,s in session.feed(x[:remain]):save(t,v,s)
            if seen!=total:raise ValueError('truncated native WAV')
            # Complete final real STFT frames, even if no next query, for
            # explicit descriptor audit done by caller; model state not changed.
            head=session.head;tok=session.tokenizer
            diagnostics=dict(total_pcm_samples=total,consumed_pcm_samples=session.received,raw_pcm_sha256=h.hexdigest(),max_residual_pcm_samples=tok.max_residual,max_input_piece_samples=tok.max_input_chunk,max_combined_pcm_samples=tok.max_combined,feature_frames_consumed=tok.frames)
    else:
        head=AudioEventSession(mode,source_sha,kind)
        with feature_rows(p) as (n,iterator):
            stop=((int((n-1)*HOP+N)//QUERY)*QUERY)
            if limit is not None:stop=min(stop,HIST+(limit-1)*QUERY)
            q=HIST
            for r in iterator:
                # Complete query as soon as next source token is in the future.
                while q<=stop and int(r[1])>q:
                    v,s=head.query(q);save(q,v,s);q+=QUERY
                # All frames still validated (integrity), but no prediction after stop.
                head.push(*r)
            while q<=stop:
                v,s=head.query(q);save(q,v,s);q+=QUERY
            diagnostics=dict(total_feature_frames=n)
    if not rows:raise ValueError('no complete actual causal histories')
    diagnostics['max_retained_feature_frames']=head.max_ring
    with tempfile.TemporaryDirectory(prefix='.audio-event-stream-',dir=out.parent) as td:
        publish=Path(td)/'result';publish.mkdir()
        np.savez_compressed(publish/'audio-events.npz',query_sample=np.asarray(times,np.int64),probability=np.stack(scores))
        (publish/'world-state.json').write_text(json.dumps(rows,indent=2))
        report=dict(wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu,peak_kib=peak_kib(),queries=len(times),source_kind=kind,source_sha256=source_sha,weight_sha256=sha(head.model.path),model_params=head.model.params,mode=mode,tasks=list(TASKS),implementation='causal_feature_pcm_stream',diagnostics=diagnostics)
        (publish/'runtime.json').write_text(json.dumps(report,indent=2))
        if out.exists():out.rmdir()
        os.replace(publish,out)
    return report
