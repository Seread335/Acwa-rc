"""Verify a locally created Fast AV index from its actual original media."""
import pathlib,sys,json,collections
import numpy as np,av
from fast_search import verify_index
from fast_av_timeline import sha,NativeEvidenceIndex
from single_decode import decode_one
from visual_specialist import choices,extract
def run(path):
    p=pathlib.Path(path);r,b=verify_index(p);f=next(p.glob('original.*'))
    pts,raw,tl,sr,origin,picked=decode_one(f);z=np.load(p/'source_meta.npz',allow_pickle=False)
    assert np.array_equal(pts,z['source_video_pts']) and np.array_equal(raw,z['decoded_pcm'])
    assert np.array_equal(tl,z['audio_frame_pts']) and int(z['sr'])==sr and float(z['origin'])==origin
    ix=NativeEvidenceIndex(p/'evidence');c=collections.Counter()
    for row,bb in zip(r['windows'],b):
        lo,hi=row['span_s'];ii,px=(picked[lo//2] if hi-lo==2 else (choices(pts,(lo,hi),8),extract(f,choices(pts,(lo,hi),8))));v=bb['video'];assert np.array_equal(ii,v['source_frame_indices']) and np.array_equal(pts[ii],v['source_frame_pts'])
        assert np.array_equal(np.array([sha(x) for x in px]),v['pixel_sha'])
        for mod,s in row['streams'].items():
            for k in s['keys']:
                _,_,sp,avail=ix._open(k);assert np.all(sp==[lo,hi]) and np.all(avail==hi);c['streams']+=1
            c['arrays']+=len(bb[mod]);c['bytes']+=sum(a.nbytes for a in bb[mod].values())
        c['physical_selected_frames']+=len(ii)
    return {'PASS':True,'source_sha256':r['source_sha256'],'source_frames':len(pts),'pcm_samples_per_channel':len(raw),'windows':len(b),'counts':dict(c)}
if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('Usage: python verify_fast.py index')
    print(json.dumps(run(sys.argv[1]),indent=2))
