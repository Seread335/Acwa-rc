"""Create a self-contained viewer of actual numeric token output, no network."""
import argparse,base64,json,hashlib
from pathlib import Path
import numpy as np
from acwa_world.evidence_reader import WorldEvidenceReader
def render(directory,out):
    reader=WorldEvidenceReader(directory)
    with np.load(Path(directory)/'sensor_tokens.npz',allow_pickle=False) as a:
        arrays={}
        for key in ('offsets','frame','voxel_key','xyz_m','color_mean','sampled_ray_count','rgb_projected_ray_count','distinct_frame_support','audio_values','audio_valid','audio_timing'):
            x=np.ascontiguousarray(a[key]);arrays[key]={'dtype':x.dtype.str,'shape':x.shape,'bytes':base64.b64encode(x.tobytes()).decode('ascii')}
    metadata=reader.metadata
    data={'metadata':metadata,'arrays':arrays,'npz_sha256':reader.npz_sha256,'metadata_sha256':reader.metadata_sha256}
    template=Path(__file__).with_name('sensor-view-template.html').read_text(encoding='utf-8')
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(template.replace('/*__ACTUAL_DATA__*/',json.dumps(data,separators=(',',':'))),encoding='utf-8')
    return {'queries':len(reader),'bytes':out.stat().st_size,'sha256':hashlib.file_digest(out.open('rb'),'sha256').hexdigest()}
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',required=True);p.add_argument('--out',required=True);a=p.parse_args();print(json.dumps(render(a.input,a.out)))
