import pathlib,json,zipfile,numpy as np
from ground_cli import find
R=pathlib.Path('reserve');D=pathlib.Path('data');T=R/'tokens'
result=json.load(open(R/'results.json'))
act=json.loads(zipfile.ZipFile(D/'challenge_action_localisation_valid_annotations.zip').read('challenge_action_localisation_valid.json'))
snd=json.loads(zipfile.ZipFile(D/'challenge_sound_localisation_valid_annotations.zip').read('challenge_sound_localisation_valid.json'))
checked=0;hits=0
for r in result['events']['joint']['rows']:
 n,l=r['id'],r['label'];z=np.load(T/n/'memory.npz');m=json.load(open(T/n/'manifest.json'));duration=m['video_duration'];a=find(z['memory'],z['location'],duration,l,'.');assert a['status']=='ranked'
 pred=a['time_bins'][0];b=int(pred['start_s']/2);assert b==r['pred_bin'],(n,l,b,r['pred_bin'])
 typ,label=l.split(': ',1);items=(act[n]['action_localisation'] if typ=='action' else snd[n]['sound_localisation']);iv=[(max(0,x['timestamps'][0]/1e6),min(duration,x['timestamps'][1]/1e6)) for x in items if x['label']==label]
 hit=any(min(pred['end_s'],y)>max(pred['start_s'],x) for x,y in iv);assert hit==r['hit'];hits+=hit;checked+=1
assert checked==result['event_queries'] and hits==result['events']['joint']['hits']
print(dict(independent_joint_ensemble_readout_queries=checked,official_temporal_overlap_hits=hits,passes=True))
