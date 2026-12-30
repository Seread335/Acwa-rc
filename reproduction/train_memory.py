"""ACTUAL trainable shared query-conditioned audiovisual memory. No pretrained backbone weights updated.
Clip-level training/tuning separation; all labels from official recorded-video questions.
"""
import json,pathlib,time,hashlib,sys,math,random,resource,os
import numpy as np, torch
from torch import nn
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize
torch.set_num_threads(3);torch.set_num_interop_threads(1)
D=pathlib.Path('data');O=pathlib.Path('tokens');R=pathlib.Path('learned');R.mkdir(exist_ok=True)
scope=json.load(open(D/'scope.json'));questions=json.load(open(D/'questions.json'));labels=json.load(open(D/'labels.locked.json'))
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
class Dataset:
 def __init__(self):
  self.groups={}
  for row in scope['rows']:
   if row['role']=='reserve':continue
   n=row['id'];p=O/n
   if not (p/'manifest.json').exists():continue
   man=json.load(open(p/'manifest.json'));assert not man['explicit_q_labels_loaded'];assert sha(p/'memory.npz')==man['memory_sha256']
   z=np.load(p/'memory.npz');q=questions[n]['questions'];assert list(z['question_ids'])==[x['id'] for x in q]
   y=np.array([labels[n]['correct'][str(x['id'])] for x in q],np.int64)
   x=z['memory'];loc=z['location'];text=z['text'];assert np.isfinite(x).all() and np.isfinite(text).all()
   assert text.shape==(len(y),3,2048) and len(loc)==len(x) and len(y)>0
   self.groups[n]=dict(row=row,x=normalize(x),text=normalize(text.reshape(-1,2048)).reshape(text.shape),loc=loc,y=y,q=q)
  self.train=[r['id'] for r in scope['rows'] if r['role']=='train' and r['id'] in self.groups]
  self.dev=[r['id'] for r in scope['rows'] if r['role']=='dev' and r['id'] in self.groups]
  self.reserve=[r['id'] for r in scope['rows'] if r['role']=='reserve']
  assert not (set(self.train)&set(self.dev) or set(self.groups)&set(self.reserve))
def fit_transform(ds,ids,seed=42):
 X=np.concatenate([ds.groups[k]['x'] for k in ids])
 Q=np.concatenate([ds.groups[k]['text'].reshape(-1,2048) for k in ids])
 dim=min(128,len(X)-1,len(Q)-1);assert dim>=16
 # two separate TRAIN-only PCA bases; no label information. Deterministic whitening with small-component floor.
 px=PCA(n_components=dim,svd_solver='randomized',random_state=seed).fit(X)
 pq=PCA(n_components=dim,svd_solver='randomized',random_state=seed).fit(Q)
 def apply(p,x):
  a=p.transform(x);std=np.maximum(np.sqrt(p.explained_variance_),1e-4);return np.clip(a/std,-8,8).astype(np.float32)
 g={}
 for k,r in ds.groups.items():
  x=apply(px,r['x']);q=apply(pq,r['text'].reshape(-1,2048)).reshape(-1,3,dim)
  loc=r['loc'];time_=np.clip(loc[:,1]/r['row']['duration'],0,1)
  feat=np.stack([loc[:,0]==0,loc[:,0]==1,time_,np.sin(np.pi*time_),np.cos(np.pi*time_),loc[:,2],loc[:,3]],axis=-1).astype(np.float32)
  g[k]=dict(x=torch.tensor(np.concatenate([x,feat],axis=1)),q=torch.tensor(q),y=torch.tensor(r['y']),loc=loc)
 return g,px,pq,dim
from memory_model import MemoryReadout
def seed_all(seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
def metrics(model,g,ids,return_preds=False):
 model.eval();rows=[];loss=[]
 with torch.no_grad():
  for k in ids:
   t=g[k];logits=model(t['q'],t['x']);prob=torch.softmax(logits,dim=-1)
   loss.append(float(nn.functional.cross_entropy(logits,t['y'])))
   row=dict(id=k,truth=t['y'].tolist(),prediction=logits.argmax(-1).tolist(),prob=prob.tolist(),logits=logits.tolist())
   if return_preds and model.mode.startswith('attention'):
    _,w=model(t['q'],t['x'],return_weights=True);inds=logits.argmax(-1);selected=w[torch.arange(len(inds)),inds];val,idx=selected.topk(min(3,len(t['loc'])),dim=-1)
    row['top_attention_input_regions']=[[dict(location=t['loc'][j].tolist(),weight=float(a)) for j,a in zip(ii,vv)] for ii,vv in zip(idx.tolist(),val.tolist())]
   rows.append(row)
 correct=sum(sum(a==b for a,b in zip(r['truth'],r['prediction'])) for r in rows);n=sum(len(r['truth']) for r in rows)
 result=dict(correct=correct,total=n,accuracy=correct/max(1,n),group_mean_loss=float(np.mean(loss)))
 if return_preds:result['predictions']=rows
 return result
def fit(g,dim,ids,mode,hidden,epochs,seed,tune=None):
 seed_all(seed);m=MemoryReadout(dim,hidden,mode)
 initial={k:v.detach().clone() for k,v in m.state_dict().items()};initial_hash=hashlib.sha256(b''.join(v.numpy().tobytes() for v in initial.values())).hexdigest()
 opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.02)
 curves=[]; rng=np.random.default_rng(seed);start=time.perf_counter()
 for epoch in range(1,epochs+1):
  m.train();order=rng.permutation(ids);losses=[]
  for ib in range(0,len(order),4):
   opt.zero_grad(set_to_none=True);ls=[]
   for k in order[ib:ib+4]:
    r=g[k];logits=m(r['q'],r['x']);ls.append(nn.functional.cross_entropy(logits,r['y']))
   loss=torch.stack(ls).mean();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();losses.append(float(loss.detach()))
  if epoch in (1,5,10,20,40,60,80,120,epochs):
   tr=metrics(m,g,ids);row=dict(epoch=epoch,loss=float(np.mean(losses)),train=tr)
   if tune:row['tune']=metrics(m,g,tune)
   curves.append(row)
 curves[-1]['initial_sha256']=initial_hash
 curves[-1]['parameter_max_abs_change']=max(float((v-initial[k]).abs().max()) for k,v in m.state_dict().items())
 assert curves[-1]['parameter_max_abs_change']>0
 return m,curves,time.perf_counter()-start
def ridge(g,ids,eval_ids):
 def features(r):
  q=r['q'].numpy();mem=r['x'].numpy()[:,:q.shape[-1]].mean(0);m=np.broadcast_to(mem,q.shape)
  return np.concatenate([q,m,q*m,abs(q-m)],axis=-1).reshape(-1,q.shape[-1]*4)
 X=np.concatenate([features(g[k]) for k in ids]);y=np.concatenate([np.eye(3)[g[k]['y'].numpy()].reshape(-1) for k in ids]);w=np.concatenate([np.full(len(g[k]['y'])*3,1/len(g[k]['y'])) for k in ids])
 reg=Ridge(alpha=10).fit(X,y,sample_weight=w)
 rows=[]
 for k in eval_ids:
  r=g[k];l=reg.predict(features(r)).reshape(-1,3);rows.append(dict(id=k,truth=r['y'].tolist(),prediction=l.argmax(-1).tolist(),logits=l.tolist()))
 return dict(correct=sum(sum(a==b for a,b in zip(x['truth'],x['prediction'])) for x in rows),total=sum(len(x['truth']) for x in rows),predictions=rows)
def ensemble(rows):
 base=rows[0]['predictions'];out=[]
 for i,r in enumerate(base):
  avg=np.mean([a['predictions'][i]['prob'] for a in rows],axis=0);out.append(dict(id=r['id'],truth=r['truth'],prediction=avg.argmax(1).tolist(),prob=avg.tolist()))
 return dict(correct=sum(sum(a==b for a,b in zip(x['truth'],x['prediction'])) for x in out),total=sum(len(x['truth']) for x in out),predictions=out)
if __name__=='__main__':
 ds=Dataset();assert len(ds.train)>=24 and len(ds.dev)>=8,(len(ds.train),len(ds.dev))
 # Predetermined internal tune: last round (or last available round), separated by clip, no external dev use.
 top=max(ds.groups[n]['row']['round'] for n in ds.train);tune=[n for n in ds.train if ds.groups[n]['row']['round']==top];fit_ids=[n for n in ds.train if n not in tune]
 assert len(fit_ids)>=16 and len(tune)>=4
 print('TRAIN',len(ds.train),'internal tune',len(tune),'external DEV',len(ds.dev),'unopened reserve',len(ds.reserve),flush=True)
 locked=dict(train=ds.train,dev=ds.dev,internal_fit=fit_ids,internal_tune=tune,reserve=ds.reserve,selection='PCA TRAIN fit only; choose hidden/epochs by tune group mean loss only, external dev not consulted; final three predetermined seeds 42/43/44, ensemble mean; nested train rounds; grouped CE weights per clip.')
 (R/'train-split.lock.json').write_text(json.dumps(locked,indent=2))
 tune_g,_,_,d=fit_transform(ds,fit_ids)
 trials=[]
 for mode in ['text','mean','last','attention']:
  for h in ([64,128] if mode=='attention' else [64]):
   m,curve,s=fit(tune_g,d,fit_ids,mode,h,60,42,tune)
   for row in curve:
    if row['epoch'] in [10,20,40,60]:trials.append(dict(mode=mode,hidden=h,epoch=row['epoch'],tune_loss=row['tune']['group_mean_loss'],tune_correct=row['tune']['correct'],tune_total=row['tune']['total'],train=row['train']))
   print('TUNE',mode,h,curve[-1],round(s,2),flush=True)
 selected={mode:min([r for r in trials if r['mode']==mode],key=lambda r:(r['tune_loss'],r['epoch'],r['hidden'])) for mode in ['text','mean','last','attention']}
 (R/'selection.lock.json').write_text(json.dumps(dict(trials=trials,selected=selected),indent=2));print('FROZEN',selected,flush=True)
 # Evaluate external DEV only after selection lock, no later tuning on these outcomes.
 g,px,pq,d=fit_transform(ds,ds.train)
 np.savez_compressed(R/'train_only_pca.npz',memory_mean=px.mean_,memory_components=px.components_,memory_variance=px.explained_variance_,text_mean=pq.mean_,text_components=pq.components_,text_variance=pq.explained_variance_)
 final={}
 for mode,c in selected.items():
  runs=[]
  for seed in (42,43,44):
   m,curve,s=fit(g,d,ds.train,mode,c['hidden'],c['epoch'],seed)
   pred=metrics(m,g,ds.dev,True);tr=metrics(m,g,ds.train);params=sum(p.numel() for p in m.parameters())
   # Non-pickle safe serialization.
   np.savez_compressed(R/f'{mode}-seed{seed}.npz',**{k:v.detach().cpu().numpy() for k,v in m.state_dict().items()})
   runs.append(dict(seed=seed,parameters=params,train=tr,dev=pred,curves=curve,seconds=s))
   print('FIT',mode,seed,params,tr,pred['correct'],pred['total'],round(s,2),flush=True)
  final[mode]=dict(seeds=runs,ensemble=ensemble([v['dev'] for v in runs]))
 for mode in ('attention_video','attention_audio'):
  c=selected['attention'];runs=[]
  for seed in (42,43,44):
   m,curve,s=fit(g,d,ds.train,mode,c['hidden'],c['epoch'],seed);pred=metrics(m,g,ds.dev,True);tr=metrics(m,g,ds.train);params=sum(x.numel() for x in m.parameters())
   np.savez_compressed(R/f'{mode}-seed{seed}.npz',**{k:v.detach().cpu().numpy() for k,v in m.state_dict().items()})
   runs.append(dict(seed=seed,parameters=params,train=tr,dev=pred,curves=curve,seconds=s));print('FIT',mode,seed,params,pred['correct'],pred['total'],flush=True)
  final[mode]=dict(seeds=runs,ensemble=ensemble([v['dev'] for v in runs]))
 final['ridge']=ridge(g,ds.train,ds.dev)
 lc=[];c=selected['attention']
 for n in (16,32,len(ds.train)):
  if n>len(ds.train):continue
  ids=ds.train[:n];gg,_,_,dd=fit_transform(ds,ids);m,cur,s=fit(gg,dd,ids,'attention',c['hidden'],c['epoch'],42);ev=metrics(m,gg,ds.dev,True);lc.append(dict(groups=n,questions=sum(len(ds.groups[x]['y']) for x in ids),dev=ev,train=metrics(m,gg,ids),curves=cur,seconds=s));print('CURVE',n,ev['correct'],ev['total'],flush=True)
 out=dict(train_groups=len(ds.train),train_questions=sum(len(ds.groups[x]['y']) for x in ds.train),dev_groups=len(ds.dev),dev_questions=sum(len(ds.groups[x]['y']) for x in ds.dev),selected=selected,methods=final,learning_curve=lc,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,limits='Frozen native AV and text features; new trained readout, not modified foundation transformer; independent clips but participant identity unknown; DEV only no reserve evaluation.')
 (R/'results.json').write_text(json.dumps(out,indent=2))
 print('RESULTS',[(k,v.get('ensemble',v)['correct'],v.get('ensemble',v)['total']) for k,v in final.items()],flush=True)
