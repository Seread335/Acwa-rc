"""Verify packaged genuine learned checkpoints and sample identities."""
from pathlib import Path
import hashlib,json
import numpy as np
BASE=Path(__file__).resolve().parents[1]
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify(base=BASE):
    base=Path(base);manifest=json.loads((base/'evidence/release-manifest.json').read_text(encoding='utf-8'))
    counts={}
    for rec in manifest['checkpoints']:
        p=base/rec['path']
        if digest(p)!=rec['sha256']:raise ValueError('Checkpoint SHA mismatch: '+p.name)
        with np.load(p,allow_pickle=False) as a:
            actual=sum(a[k].size for k in rec['learned_keys'])
            if actual!=rec['learned_scalars']:raise ValueError('Checkpoint count mismatch')
            if any(not np.isfinite(a[k]).all() for k in rec['learned_keys']):raise ValueError('Nonfinite checkpoint')
        counts[p.name]=actual
    for rec in manifest['sample_files']:
        p=base/rec['path']
        if digest(p)!=rec['sha256'] or p.stat().st_size!=rec['bytes']:raise ValueError('Sample identity mismatch: '+p.name)
    return {'learned_scalars_by_checkpoint':counts,'stored_learned_scalars':sum(counts.values()),'checkpoints':len(counts),'sample_files_verified':len(manifest['sample_files']),'scope':'Individual independently learned heads, not one connected model. Hash match establishes file identity, not generalization.'}
if __name__=='__main__':print(json.dumps(verify(),indent=2))
