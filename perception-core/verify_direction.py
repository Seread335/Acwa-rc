"""Audit a caller's actual direction package/cache. No fixture or model download."""
import argparse
import json
import pathlib
import numpy as np
from direction_session import DirectionSession, calculate, CLOCK, digest

def verify(package, root):
    s=DirectionSession(root);a=s.arrays
    package=pathlib.Path(package)
    if digest(package)!=s.metadata["package_sha256"]:
        raise ValueError("original input package hash differs")
    with np.load(package,allow_pickle=False) as z:
        inputs={k:z[k] for k in z.files}
    rerun=calculate(period_us=s.metadata["period_us"],**inputs)
    for k,v in rerun.items():
        if a[k].dtype!=v.dtype or a[k].shape!=v.shape or not np.array_equal(a[k],v,equal_nan=True):
            raise ValueError("exact replay mismatch: "+k)
    frame=s.manifest["frame"];count=0
    for t in a["at_us"]:
        t=int(t)
        if s.at(t,t-1,frame=frame)["status"]!="unknown":
            raise ValueError("future observation leaked")
        result=s.at(t,int(a["available_us"][count]),frame=frame)
        if (result["status"]=="observed")!=bool(a["pose_valid"][count]):
            raise ValueError("pose gating mismatch")
        count+=1
    return dict(status="PASS",exact_arrays=len(rerun),checked_frames=count,
                check="retrospective exact replay, not accuracy or generalization")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("package");p.add_argument("cache")
    x=p.parse_args();print(json.dumps(verify(x.package,x.cache),indent=2))
