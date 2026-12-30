"""Typed numeric sensory evidence, not a learned semantic tokenizer.

Current spatial estimates and causal native microphone descriptors share the
actual device clock. No historical fill, no text, no source inference.
"""
from pathlib import Path
import json, tempfile
import numpy as np
from .audio import BANDS

FIELDS=('rms_dbfs','raw_peak_s16',*(f'band_relative_db_{i}' for i in range(11)),
        'spectral_centroid_hz','rms_delta_db',*(f'band_delta_db_{i}' for i in range(11)))
SPATIAL={
 'voxel_key': ('<i4',(3,)),
 'xyz_m': ('<f8',(3,)),
 'color_mean': ('<f8',(3,)),
 'sampled_ray_count': ('<i4',()),
 'rgb_projected_ray_count': ('<i4',()),
 'distinct_frame_support': ('<i4',()),
}
FRAME_KEYS=('query_ns','stereo_ns','pose_ns','rgb_frame_index','stereo_pair_index')
AUDIO_TIMES=('first_ns','last_ns','sample_start_index','sample_end_exclusive','audio_to_query_gap_ns')

def acoustic(a):
    values=np.full((8,len(FIELDS)),np.nan,dtype='<f8')
    timing=np.full(len(AUDIO_TIMES),-1,dtype='<i8')
    sha=np.zeros(32,np.uint8)
    if a is not None:
        timing[:]=[a[k] for k in AUDIO_TIMES]
        assert timing[3]-timing[2]==8000
        values[:,0]=a['rms_dbfs'];values[:,1]=a['raw_peak']
        values[:,2:13]=a['band_relative_db']
        values[:,13]=[np.nan if x is None else x for x in a['spectral_centroid_hz']]
        if a['rms_change_db'] is not None:values[:,14]=a['rms_change_db']
        if a['band_change_db'] is not None:values[:,15:]=a['band_change_db']
        sha[:]=np.frombuffer(bytes.fromhex(a['window_sha256']),np.uint8)
    return values,np.isfinite(values),timing,sha

class SensorTokenSession:
    """Spool typed current-query spatial data; only one spatial query in memory.
    Frame/acoustic metadata retained at one compact row per query. No pickle."""
    def __init__(self,out,source_sha,pose_sha,calibration):
        self.out=Path(out)
        self.source_sha=source_sha;self.pose_sha=pose_sha;self.calibration=calibration
        self.offsets=[0];self.frames=[];self.hashes=[];self.audio=[];self.mask=[];self.times=[];self.audio_sha=[]
        self.file=None;self.tmp=None
    def _open(self):
        if self.file is None:
            self.tmp=tempfile.TemporaryDirectory(prefix='.sensor-tokens-',dir=self.out)
            self.file={k:(Path(self.tmp.name)/k).open('wb') for k in SPATIAL}
    def append(self,grouping,vox,rgb_indices,scene):
        self._open()
        keys,inv,count,sums,csums=grouping
        n=len(keys);rgb_count=np.bincount(inv[rgb_indices],minlength=n)
        support=np.fromiter((vox[tuple(k.tolist())][2] for k in keys),np.int32,n)
        data=(keys,sums/count[:,None],csums/count[:,None],count,rgb_count,support)
        for (k,(dtype,tail)),a in zip(SPATIAL.items(),data):
            x=np.asarray(a,dtype=dtype)
            assert x.shape==(n,*tail)
            self.file[k].write(x.tobytes())
        self.offsets.append(self.offsets[-1]+n)
        f=[scene[k] for k in ('query_ns','stereo_capture_ns','pose_timestamp_ns','rgb_frame_index','stereo_pair_index')]
        if self.frames and f[0]<=self.frames[-1][0] or f[1]>f[0] or f[2]>f[1]:raise ValueError('noncausal token times')
        self.frames.append(f)
        self.hashes.append([np.frombuffer(bytes.fromhex(x),np.uint8) for x in scene['source_hashes']])
        a,m,t,h=acoustic(scene['audio'])
        if m.any() and not (t[0]<=t[1]<=f[0] and t[4]==f[0]-t[1]):raise ValueError('noncausal audio')
        self.audio.append(a);self.mask.append(m);self.times.append(t);self.audio_sha.append(h)
    def save(self):
        if not self.frames:raise ValueError('empty tokens')
        for fd in self.file.values():fd.close()
        n=self.offsets[-1]
        arr={k:np.memmap(Path(self.tmp.name)/k,mode='r',dtype=dtype,shape=(n,*tail)) if n else np.empty((0,*tail),dtype=dtype) for k,(dtype,tail) in SPATIAL.items()}
        arr.update(offsets=np.array(self.offsets,dtype='<i8'),frame=np.asarray(self.frames,dtype='<i8'),frame_sha256=np.asarray(self.hashes,np.uint8),
                   audio_values=np.stack(self.audio),audio_valid=np.stack(self.mask),audio_timing=np.asarray(self.times,dtype='<i8'),audio_sha256=np.asarray(self.audio_sha,np.uint8))
        path=self.out/'sensor_tokens.npz';np.savez_compressed(path,**arr)
        staging=sum((Path(self.tmp.name)/k).stat().st_size for k in SPATIAL);del arr;self.tmp.cleanup()
        md={'schema':'acwa.sensory-evidence.v1','source_sha256':self.source_sha,'pose_sha256':self.pose_sha,
            'coordinate_frame':'estimated Basalt world metres, supplied offline VIO; not true scanner geometry','voxel_size_m':.05,
            'spatial_fields':{k:{'dtype':d,'tail_shape':list(s)} for k,(d,s) in SPATIAL.items()},
            'spatial_scope':'only current stereo LR-consistent estimates, stride-3 grid; centroid and color are means within current voxel; support counts prior + current distinct frames; RGB projection is not verified surface association; nonprojected color repeats left grayscale; no historical fill',
            'frame_fields':FRAME_KEYS,'frame_sha256_order':['native_left','native_right','native_rgb'],
            'audio_fields':FIELDS,'audio_timing_fields':AUDIO_TIMES,'sample_rate_hz':16000,'channels':8,'samples_per_window':8000,
            'audio_band_edges_hz':BANDS.tolist(),'audio_scope':'direct physical microphone PCM; feature mask false means unknown, NaN values, absent timing -1, absent hash zeros; no transcription/source localization; spectral band values relative, not calibrated SPL',
            'calibration':self.calibration,'queries':len(self.frames),'spatial_tokens':n,'channel_tokens_present':int(np.any(self.mask,axis=-1).sum()),
            'npz_bytes':path.stat().st_size,'spatial_staging_bytes':staging}
        (self.out/'sensor_tokens.json').write_text(json.dumps(md,indent=2))
        return md

def query_tokens(archive,index):
    """Load a single logical observation; caller owns open np.load archive.
    For repeated access cache arrays once locally; NPZ itself is compressed."""
    off=archive['offsets'];i=int(index)
    if not 0<=i<len(off)-1:raise IndexError(i)
    sl=slice(int(off[i]),int(off[i+1]))
    return {**{k:archive[k][sl] for k in SPATIAL},**{k:archive[k][i] for k in ('frame','frame_sha256','audio_values','audio_valid','audio_timing','audio_sha256')}}
