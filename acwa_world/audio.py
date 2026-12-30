"""Native waveform descriptors: no transcription, source direction or meaning claims."""
import numpy as np
from .scene_core import native_audio
BANDS=np.array([0,80,160,250,400,630,1000,1600,2500,4000,6000,8001],np.float64)
def describe(pcm,sample_rate,previous=None):
 if pcm.ndim!=2 or pcm.dtype!=np.int16 or sample_rate!=16000 or len(pcm)!=8000:raise ValueError('Expected actual 0.5s 16kHz signed PCM window')
 r=native_audio(pcm,None if previous is None else previous['rms_dbfs'])
 x=pcm.astype(np.float64)/32768.;n=400;hop=160
 # 25ms actual waveform windows, no padding or invented samples.
 frames=np.lib.stride_tricks.sliding_window_view(x,n,axis=0)[::hop]
 spec=np.abs(np.fft.rfft(frames*np.hanning(n),axis=-1))**2
 freq=np.fft.rfftfreq(n,1/sample_rate);power=spec.mean(0)
 bins=np.stack([power[:,(freq>=a)&(freq<b)].sum(1) for a,b in zip(BANDS[:-1],BANDS[1:])],axis=-1)
 total=power.sum(-1);cent=np.divide((power*freq).sum(-1),total,out=np.zeros_like(total),where=total>0)
 bdb=10*np.log10(np.maximum(bins,1e-12))
 r.update(band_edges_hz=BANDS.tolist(),band_relative_db=bdb.tolist(),spectral_centroid_hz=[float(y) if t>0 else None for y,t in zip(cent,total)],native_stft_windows=len(frames),band_change_db=None if previous is None else (bdb-np.asarray(previous['band_relative_db'])).tolist(),source_position_m=None,source_bearing=None,source_activity=None)
 return r
