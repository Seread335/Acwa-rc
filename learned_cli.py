"""Research candidate readout. Uses actual stored native-token-derived memory; no label files needed."""
import argparse,json,pathlib,torch,numpy as np
from sklearn.preprocessing import normalize
from memory_model import MemoryReadout
torch.set_num_threads(3)
def query(memory_path,question_index,duration,modeldir,mode='attention'):
 z=np.load(memory_path);loc=z['location'];config=json.load(open(modeldir/'selection.lock.json'))['selected']['attention' if mode.startswith('attention') else mode]
 pca=np.load(modeldir/'train_only_pca.npz')
 def pca_apply(x,prefix):
  x=normalize(x);u=(x-pca[prefix+'_mean'])@pca[prefix+'_components'].T
  return np.clip(u/np.maximum(np.sqrt(pca[prefix+'_variance']),1e-4),-8,8).astype(np.float32)
 x=pca_apply(z['memory'],'memory');q=pca_apply(z['text'][question_index],'text');dim=q.shape[-1];t=np.clip(loc[:,1]/duration,0,1)
 feat=np.stack([loc[:,0]==0,loc[:,0]==1,t,np.sin(np.pi*t),np.cos(np.pi*t),loc[:,2],loc[:,3]],axis=-1).astype(np.float32)
 x=torch.from_numpy(np.concatenate([x,feat],1));q=torch.from_numpy(q[None])
 probs=[];att=[]
 with torch.inference_mode():
  for seed in (42,43,44):
   m=MemoryReadout(dim,config['hidden'],mode).eval();a=np.load(modeldir/f'{mode}-seed{seed}.npz');m.load_state_dict({k:torch.from_numpy(a[k]) for k in a.files},strict=True)
   if mode.startswith('attention'):
    y,w=m(q,x,return_weights=True);att.append(w[0].numpy())
   else:y=m(q,x)
   probs.append(torch.softmax(y[0],dim=-1).numpy())
 p=np.mean(probs,0);i=int(p.argmax());out=dict(option=i,uncalibrated_probability=p.tolist(),mode=mode,question_id=int(z['question_ids'][question_index]),note='Research choice readout; not calibrated. Attention regions are input evidence, not proof of causation.')
 if att:
  w=np.mean(att,0)[i];out['top_attended_regions']=[dict(modality='video' if loc[j,0]==0 else 'audio',model_time_s=float(loc[j,1]),grid_region_yx=loc[j,2:].tolist(),weight=float(w[j])) for j in np.argsort(w)[::-1][:3]]
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--memory',required=True);p.add_argument('--question-index',type=int,default=0);p.add_argument('--duration',type=float,required=True);p.add_argument('--modeldir',default='learned');p.add_argument('--mode',default='attention',choices=['attention','attention_video','attention_audio','mean','last','text']);a=p.parse_args();print(json.dumps(query(a.memory,a.question_index,a.duration,pathlib.Path(a.modeldir),a.mode),indent=2))
