"""Query learned sensory memory for a trained action/sound taxonomy label; no labels accessed."""
import argparse,json,pathlib,numpy as np,torch
from sklearn.preprocessing import normalize
from joint_model import JointMemory
torch.set_num_threads(3)
def project(raw,pre,key):
 return np.clip(((normalize(raw)-pre[key+'_mean'])@pre[key+'_components'].T)/np.maximum(np.sqrt(pre[key+'_variance']),1e-4),-8,8).astype(np.float32)
@torch.inference_mode()
def find(memory,loc,duration,label,root,model_mode='joint'):
 root=pathlib.Path(root);pre=np.load(root/'learned/train_only_pca.npz');ontology=np.load(root/'joint/ontology_pca.npz');vocab=ontology['labels'].tolist()
 matches=[i for i,l in enumerate(vocab) if l.lower()==label.lower()]
 if not matches:return dict(status='unknown_label',label=label,supported_labels=vocab)
 i=matches[0];lv=normalize(ontology['raw_embeddings'][i:i+1]);ev=np.clip(((lv-ontology['mean'])@ontology['components'].T)/np.maximum(np.sqrt(ontology['variance']),1e-4),-8,8).astype(np.float32)
 x=project(memory,pre,'memory');tm=np.clip(loc[:,1]/duration,0,1);feat=np.stack([loc[:,0]==0,loc[:,0]==1,tm,np.sin(np.pi*tm),np.cos(np.pi*tm),loc[:,2],loc[:,3]],axis=-1).astype(np.float32)
 bins=np.floor(loc[:,1]/2).astype(int);ub=np.unique(bins);A=np.zeros((2,len(ub),len(loc)),np.float32)
 for j,b in enumerate(ub):
  for modality in (0,1):
   ii=(bins==b)&(loc[:,0]==modality)
   if ii.any():A[modality,j,ii]=1/ii.sum()
 r=dict(x=torch.from_numpy(np.concatenate([x,feat],axis=1)),A=torch.from_numpy(A),ev=torch.from_numpy(ev))
 hidden=json.load(open(root/'learned/selection.lock.json'))['selected']['attention']['hidden'];ps=[];gs=[]
 for seed in (42,43,44):
  m=JointMemory(x.shape[-1],hidden,ev.shape[-1]).eval();w=np.load(root/f'joint/{model_mode}-seed{seed}.npz');m.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files},strict=True)
  v,g=m.event(r);ps.append(torch.softmax(v,dim=-1)[0].numpy());gs.append(g[0].numpy())
 prob=np.mean(ps,0);gate=np.mean(gs,0);rank=np.argsort(prob)[::-1]
 return dict(status='ranked',label=vocab[i],time_bins=[dict(start_s=float(ub[j]*2),end_s=float(min(ub[j]*2+2,duration)),uncalibrated_score=float(prob[j])) for j in rank[:3]],modality_gate={'video':float(gate[0]),'audio':float(gate[1])},note='Ranked candidate intervals, not verified event occurrence. Cannot infer absence or metric 3D. Model-coordinate time bins approximate.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--memory');p.add_argument('--duration',type=float);p.add_argument('--label');p.add_argument('--list-events',action='store_true');p.add_argument('--root',default='.')
 a=p.parse_args()
 if a.list_events:print('\n'.join(np.load(pathlib.Path(a.root)/'joint/ontology_pca.npz')['labels'].tolist()))
 else:
  z=np.load(a.memory);print(json.dumps(find(z['memory'],z['location'],a.duration,a.label,a.root),indent=2))
