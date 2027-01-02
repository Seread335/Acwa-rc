"""Exact, model-neutral classifier evidence over source-relative time.

The caller supplies actual classifier outputs, latent tensors and timed supports.
This is not a classifier, a semantic fact verifier, or a confidence calibrator.
"""
import argparse
import hashlib
import json
import pathlib
import re
import sys
import numpy as np

P=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'direct-av'/'native'))
from acwa_native.store import NativeTokenStore, digest

SCHEMA='acwa/classifier-readout/1'
CLOCK='source-relative microseconds'
KINDS=('logit','probability','similarity','score')
MODS=('audio','video')

def require_sha(value):
    if not isinstance(value,str) or not re.fullmatch('[0-9a-f]{64}',value):
        raise ValueError('SHA-256 identity required')
    return value

def digest_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def unknown(reason):
    return dict(status='unknown',reason=reason)

def domain(source_sha,model_sha,encoder,modality,score_kind,label_ids):
    require_sha(source_sha);require_sha(model_sha)
    if not isinstance(encoder,str) or not encoder.strip() or modality not in MODS or score_kind not in KINDS:
        raise ValueError('explicit encoder, modality, score kind required')
    if not isinstance(label_ids,list) or not label_ids or any(not isinstance(s,str) or not s.strip() for s in label_ids) or len(set(label_ids))!=len(label_ids):
        raise ValueError('unique caller-supplied ordered class labels required')
    return dict(source_sha=source_sha,model_sha=model_sha,encoder=encoder,modality=modality,score_kind=score_kind,label_ids=label_ids,clock=CLOCK,frame=None)

def check_arrays(a,nclasses,kind):
    required={'span_us','support_us','available_us','scores'}
    if not required<=set(a) or not all(k in required or k.startswith('feature_') for k in a):
        raise ValueError('invalid classifier native array keys')
    span=np.asarray(a['span_us']);support=np.asarray(a['support_us']);avail=np.asarray(a['available_us']);scores=np.asarray(a['scores'])
    n=len(span) if span.ndim else 0
    if not n or span.dtype!=np.int64 or support.dtype!=np.int64 or avail.dtype!=np.int64 or span.shape!=(n,2) or support.shape!=(n,2) or avail.shape!=(n,):
        raise ValueError('exact integer microsecond supports required')
    if (span[:,0]<0).any() or (span[:,1]<=span[:,0]).any() or (span[1:,0]<span[:-1,1]).any():
        raise ValueError('nonoverlapping chronological windows required')
    if (support[:,0]<span[:,0]).any() or (support[:,1]>span[:,1]).any() or (support[:,1]<=support[:,0]).any() or (avail<span[:,1]).any():
        raise ValueError('observed support and causal availability mismatch')
    if scores.shape!=(n,nclasses) or scores.dtype.kind!='f' or not np.isfinite(scores).all():
        raise ValueError('one finite native floating score per ordered class per window')
    if kind=='probability' and ((scores<0).any() or (scores>1).any()):
        raise ValueError('probability outside [0,1]')
    # Probability may be multi-label; do not assert normalization or calibration.
    for k,v in a.items():
        if k.startswith('feature_'):
            v=np.asarray(v)
            if v.ndim<2 or v.shape[0]!=n or not all(v.shape) or v.dtype.kind not in 'fiu' or (v.dtype.kind=='f' and not np.isfinite(v).all()):
                raise ValueError('invalid native feature array')
    return n

def ingest(package,root,*,source_sha,model_sha,encoder,modality,score_kind,label_ids):
    """Store provided exact arrays without quantization; source/model identity is a caller assertion."""
    md=domain(source_sha,model_sha,encoder,modality,score_kind,label_ids)
    root=pathlib.Path(root);package=pathlib.Path(package);h=digest(package)
    with np.load(package,allow_pickle=False) as z:a={k:z[k] for k in z.files}
    n=check_arrays(a,len(label_ids),score_kind)
    if digest(package)!=h:raise ValueError('input package changed')
    root.mkdir(parents=True,exist_ok=False)
    meta=dict(**md,source_sha256=source_sha,encoder_id='classifier/'+encoder+'@'+model_sha,package_sha256=h,record_count=n,
              note='Source/model identifiers, class ordering and support supplied by caller. Package bytes integrity verified; scores are uncalibrated model outputs, not fact.')
    NativeTokenStore(root/'native').write(a,meta)
    m=dict(schema=SCHEMA,**md,records=n,native_manifest_sha=digest(root/'native/manifest.json'))
    (root/'classifier-session.json').write_text(json.dumps(m,indent=2,ensure_ascii=False))
    return m

class ClassifierSession:
    def __init__(self,root):
        self.root=pathlib.Path(root)
        m=json.loads((self.root/'classifier-session.json').read_text())
        if m.get('schema')!=SCHEMA:raise ValueError('classifier schema')
        d=domain(*(m[k] for k in ('source_sha','model_sha','encoder','modality','score_kind','label_ids')))
        if any(m[k]!=d[k] for k in d):raise ValueError('classifier domain changed')
        native=self.root/'native'
        if any(p.is_symlink() for p in (self.root,self.root/'classifier-session.json',native,*native.iterdir())) or digest(native/'manifest.json')!=m['native_manifest_sha']:
            raise ValueError('classifier manifest changed or unsafe path')
        a,md,_=NativeTokenStore(native).load(m['source_sha'],'classifier/'+m['encoder']+'@'+m['model_sha'])
        if any(md.get(k)!=v for k,v in d.items()) or md.get('record_count')!=m['records'] or check_arrays(a,len(m['label_ids']),m['score_kind'])!=m['records']:
            raise ValueError('classifier native metadata changed')
        require_sha(md['package_sha256'])
        self.m=m;self.arrays=a;self.metadata=md
    def _select(self,at,asof,clock,frame):
        if type(at)!=int or type(asof)!=int:raise ValueError('integer source microseconds required')
        if (clock,frame)!=(CLOCK,None):return None,unknown('coordinate_or_clock_mismatch')
        span=self.arrays['span_us'];i=int(np.searchsorted(span[:,0],at,side='right')-1)
        if i<0 or at>=span[i,1]:return None,unknown('missing_classifier_observation')
        a=self.arrays
        if not a['support_us'][i,0]<=at<a['support_us'][i,1]:return None,unknown('outside_classifier_support')
        if asof<a['available_us'][i]:return None,unknown('not_yet_observed')
        return i,None
    def at(self,at,asof,*,clock=CLOCK,frame=None,top=None):
        if top is not None and (type(top)!=int or not 1<=top<=len(self.m['label_ids'])):raise ValueError('invalid top count')
        i,u=self._select(at,asof,clock,frame)
        if u is not None:return u
        a=self.arrays;s=a['scores'][i]
        order=np.argsort(-s,kind='stable')
        if top is not None:order=order[:top]
        return dict(status='observed',source_sha=self.m['source_sha'],model_sha=self.m['model_sha'],encoder=self.m['encoder'],modality=self.m['modality'],
                    clock=CLOCK,interval_us=a['span_us'][i].tolist(),support_us=a['support_us'][i].tolist(),available_after_us=int(a['available_us'][i]),
                    score_kind=self.m['score_kind'],scores_sha=digest_array(s),
                    ranked=[dict(class_index=int(j),label=self.m['label_ids'][j],score=float(s[j])) for j in order],
                    interpretation='uncalibrated classifier evidence, not verified event presence or identity')
    def native(self,at,asof,*,clock=CLOCK,frame=None):
        i,u=self._select(at,asof,clock,frame)
        if u is not None:return u
        a={k:v[i:i+1].copy() for k,v in self.arrays.items()}
        for v in a.values():v.flags.writeable=False
        return dict(status='observed',observation=self.at(at,asof,clock=clock,frame=frame),arrays=a,metadata=dict(self.metadata))
    def inspect(self):
        m=self.m
        return dict(source_sha=m['source_sha'],model_sha=m['model_sha'],encoder=m['encoder'],modality=m['modality'],
                    clock=CLOCK,frame=None,records=m['records'],classes=len(m['label_ids']),score_kind=m['score_kind'],
                    native_bytes=sum(a.nbytes for a in self.arrays.values()))

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='cmd',required=True)
    c=s.add_parser('ingest');c.add_argument('package');c.add_argument('root');c.add_argument('--source-sha',required=True);c.add_argument('--model-sha',required=True);c.add_argument('--encoder',required=True);c.add_argument('--modality',choices=MODS,required=True);c.add_argument('--score-kind',choices=KINDS,required=True);c.add_argument('--labels-json',required=True)
    c=s.add_parser('inspect');c.add_argument('root')
    c=s.add_parser('query');c.add_argument('root');c.add_argument('at',type=int);c.add_argument('asof',type=int);c.add_argument('--top',type=int)
    x=p.parse_args()
    if x.cmd=='ingest':out=ingest(x.package,x.root,source_sha=x.source_sha,model_sha=x.model_sha,encoder=x.encoder,modality=x.modality,score_kind=x.score_kind,label_ids=json.loads(pathlib.Path(x.labels_json).read_text()))
    elif x.cmd=='inspect':out=ClassifierSession(x.root).inspect()
    else:out=ClassifierSession(x.root).at(x.at,x.asof,top=x.top)
    print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
