"""Strictly causal native PCM window reader; audio packet hashes separate from state."""
import hashlib
import numpy as np
from .audio import describe

def native_packets(provider,mic):
    """Decode native Aria packets, without resampling or padding."""
    for j in range(provider.get_num_data(mic)):
        a,b=provider.get_audio_data_by_index(mic,j);v=np.asarray(a.data);t=np.asarray(b.capture_timestamps_ns,np.int64)
        if (not len(t) or len(v)!=len(t)*8 or bool(b.audio_muted) or
            (v.astype(np.int64)<-32768).any() or (v.astype(np.int64)>32767).any()):
            raise ValueError('invalid or muted original audio block')
        yield v.reshape(-1,8).astype(np.int16),t

class CausalPCM:
    """Ring of at most 8000 consumed samples/channel plus one decoded packet.

    A reader can decode a native packet that spans the current query; only its
    timestamp-eligible prefix is consumed. A private source integrity pass may
    drain later packets after inference without advancing state.
    """
    def __init__(self,packets,channels=8,window=8000):
        if channels!=8 or window!=8000:raise ValueError('only verified 16kHz 8-channel 0.5s schema supported')
        self.source=iter(packets);self.channels=channels;self.window=window
        self.pcm=np.empty((0,channels),np.int16);self.ts=np.empty(0,np.int64)
        self.pending=None;self.offset=0;self.done=False;self.closed=False
        self.decoded_count=0;self.consumed=0;self.packets=0;self.last_decoded=None;self.last_query=None
        self.pcm_hash=hashlib.sha256();self.ts_hash=hashlib.sha256()
        self.max_ring=0;self.max_packet=0;self.max_retained=0;self.max_future=0
        self.first_query_decoded_count=None;self.q=0
    def _next(self):
        if self.done:return False
        try:x,t=next(self.source)
        except StopIteration:self.done=True;return False
        if (x.ndim!=2 or x.shape!=(len(t),self.channels) or x.dtype!=np.int16 or
            t.ndim!=1 or t.dtype!=np.int64 or not len(t) or (np.diff(t)<=0).any() or
            self.last_decoded is not None and int(t[0])<=self.last_decoded):
            raise ValueError('invalid native PCM packet or nonmonotonic timestamp')
        self.pcm_hash.update(np.ascontiguousarray(x).tobytes())
        self.ts_hash.update(np.ascontiguousarray(t).tobytes())
        self.decoded_count+=len(t);self.packets+=1;self.last_decoded=int(t[-1]);self.max_packet=max(self.max_packet,len(t))
        self.pending=(x,t);self.offset=0;self.max_retained=max(self.max_retained,len(self.ts)+len(t));return True
    def _append(self,x,t):
        if not len(t):return
        self.consumed+=len(t)
        if len(t)>=self.window:
            self.pcm=x[-self.window:].copy();self.ts=t[-self.window:].copy()
        else:
            keep=self.window-len(t)
            self.pcm=np.concatenate((self.pcm[-keep:],x),axis=0)
            self.ts=np.concatenate((self.ts[-keep:],t))
        self.max_ring=max(self.max_ring,len(self.ts))
    def advance(self,t):
        """Return only a physical window ending at or before t, or None."""
        if self.closed:raise RuntimeError('audio stream audited and closed')
        if not isinstance(t,(int,np.integer)) or self.last_query is not None and t<=self.last_query:raise ValueError('query timestamps must increase')
        t=int(t);self.last_query=t
        while True:
            if self.pending is None and not self._next():break
            x,ts=self.pending
            n=int(np.searchsorted(ts,t,side='right'))
            if n<self.offset:raise ValueError('causal reader moved backwards')
            self._append(x[self.offset:n],ts[self.offset:n]);self.offset=n
            self.max_retained=max(self.max_retained,len(self.ts)+len(ts))
            if n<len(ts):break
            self.pending=None;self.offset=0
        self.q+=1
        if self.first_query_decoded_count is None:self.first_query_decoded_count=self.decoded_count
        self.max_future=max(self.max_future,self.decoded_count-self.consumed)
        assert self.decoded_count-self.consumed>=0 and (self.pending is None or self.decoded_count-self.consumed==len(self.pending[1])-self.offset)
        if len(self.ts)!=self.window or t-int(self.ts[-1])>100_000_000 or int(self.ts[-1]-self.ts[0])>510_000_000:return None
        assert int(self.ts[-1])<=t
        return self.pcm,self.ts,self.consumed
    def describe_at(self,t,previous=None):
        window=self.advance(t)
        if window is None:return None
        pcm,ts,end=window;audio=describe(pcm,16000,previous)
        audio.update(window_sha256=hashlib.sha256(np.ascontiguousarray(pcm).tobytes()).hexdigest(),first_ns=int(ts[0]),last_ns=int(ts[-1]),sample_start_index=end-self.window,sample_end_exclusive=end,audio_to_query_gap_ns=int(t)-int(ts[-1]))
        return audio
    def finish_audit(self):
        """Hash and validate unread original packets after final inference only.
        Never consumes them into the state or modifies the current window."""
        if self.closed:raise RuntimeError('already closed')
        queried_decoded=self.decoded_count;consumed=self.consumed
        self.pending=None;self.offset=0
        # Decode/hash remaining packets; discard immediately, no ring updates.
        while self._next():self.pending=None;self.offset=0
        if not self.decoded_count:raise ValueError('empty native audio')
        self.closed=True
        return dict(samples_per_channel=self.decoded_count,pcm_sha256=self.pcm_hash.hexdigest(),timestamps_sha256=self.ts_hash.hexdigest(),decoded_packets=self.packets,
                    max_consumed_ring_samples=self.max_ring,max_native_packet_samples=self.max_packet,max_retained_samples_ring_plus_packet=self.max_retained,max_decoded_future_samples_during_query=self.max_future,first_query_decoded_samples=self.first_query_decoded_count,decoded_samples_at_last_query=queried_decoded,consumed_samples_at_last_query=consumed,post_query_audit_decoded_samples=self.decoded_count-queried_decoded,query_count=self.q,post_query_audit_only=True)
