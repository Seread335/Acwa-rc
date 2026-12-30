import os,json,pathlib,math,time,hashlib,numpy as np,torch
from torch import nn
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from memory_model import MemoryReadout
torch.set_num_threads(2);torch.set_num_interop_threads(1)
D=pathlib.Path('data');T=pathlib.Path('tokens');R=pathlib.Path('learned');G=pathlib.Path('grounding');J=pathlib.Path('joint');J.mkdir(exist_ok=True)
split=json.load(open(R/'train-split.lock.json'));sel=json.load(open(R/'selection.lock.json'))['selected']['attention'];pca=np.load(R/'train_only_pca.npz');labels=json.load(open(D/'labels.locked.json'));events=json.load(open(G/'events.json'));ont=np.load(G/'train_ontology_embeddings.npz');vocab=ont['labels'].tolist();lv=normalize(ont['embeddings']);lp=PCA(n_components=min(32,len(lv)-1),random_state=42).fit(lv)
lf=np.clip(lp.transform(lv)/np.maximum(np.sqrt(lp.explained_variance_),1e-4),-8,8).astype(np.float32);np.savez_compressed(J/'ontology_pca.npz',mean=lp.mean_,components=lp.components_,variance=lp.explained_variance_,labels=ont['labels'],raw_embeddings=ont['embeddings'])
def proj(x,k):
 x=normalize(x);return np.clip(((x-pca[k+'_mean'])@pca[k+'_components'].T)/np.maximum(np.sqrt(pca[k+'_variance']),1e-4),-8,8).astype(np.float32)
g={}
for n in split['train']+split['dev']:
 z=np.load(T/n/'memory.npz');loc=z['location'];duration=events[n]['duration'];tm=np.clip(loc[:,1]/duration,0,1)
 x=proj(z['memory'],'memory');q=proj(z['text'].reshape(-1,2048),'text').reshape(len(z['text']),3,-1);dim=q.shape[-1]
 feat=np.stack([loc[:,0]==0,loc[:,0]==1,tm,np.sin(np.pi*tm),np.cos(np.pi*tm),loc[:,2],loc[:,3]],axis=-1).astype(np.float32)
 bins=np.floor(loc[:,1]/2.).astype(int);ub=np.unique(bins);A=np.zeros((2,len(ub),len(loc)),np.float32)
 for j,b in enumerate(ub):
  for modality in (0,1):
   ii=(bins==b)&(loc[:,0]==modality)
   if ii.any():A[modality,j,ii]=1/ii.sum()
 ev_names=[];E=[];target=[]
 for name,intervals in events[n]['events'].items():
  if name not in vocab:continue
  scores=np.array([sum(max(0,min(float(2*(b+1)),hi,duration)-max(float(2*b),lo)) for lo,hi in intervals) for b in ub],np.float32)
  if scores.sum()<=0:continue
  ev_names.append(name);E.append(lf[vocab.index(name)]);target.append(scores/scores.sum())
 assert E
 g[n]=dict(x=torch.tensor(np.concatenate([x,feat],1)),q=torch.tensor(q),y=torch.tensor([labels[n]['correct'][str(i)] for i in z['question_ids']],dtype=torch.long),A=torch.tensor(A),ev=torch.tensor(np.stack(E)),target=torch.tensor(np.stack(target)),ev_names=ev_names,bins=ub,raw=z['memory'])
class Joint(MemoryReadout):
 def __init__(self):
  super().__init__(dim,sel['hidden'],'attention')
  self.eq=nn.Sequential(nn.Linear(lf.shape[1],self.hidden),nn.LayerNorm(self.hidden),nn.GELU(),nn.Dropout(.15))
  self.gate=nn.Linear(lf.shape[1],2)
 def event(self,r):
  k=self.kproj(r['x']);q=self.eq(r['ev']);score=(q@k.T)/math.sqrt(self.hidden)
  b=torch.einsum('lt,mbt->lmb',score,r['A']);valid=(r['A'].sum(-1)>0).float()
  g=torch.softmax(self.gate(r['ev']),dim=-1);w=g[:,:,None]*valid[None,:,:];w=w/w.sum(1,keepdim=True).clamp_min(1e-6)
  return (b*w).sum(1),g
def ev_metrics(m,ids):
 m.eval();rows=[];qa=[]
 with torch.no_grad():
  for n in ids:
   r=g[n];scores,gate=m.event(r);prob=torch.softmax(scores,dim=-1).numpy();target=r['target'].numpy();pred=prob.argmax(1)
   for i,name in enumerate(r['ev_names']):
    s=prob[i];y=target[i];order=np.argsort(s)[::-1];rank=int(np.flatnonzero(y[order]>0)[0])+1
    rows.append(dict(id=n,label=name,pred_bin=int(r['bins'][pred[i]]),target_bins=r['bins'][y>0].tolist(),hit=bool(y[pred[i]]>0),rr=1/rank,gate=gate[i].tolist(),scores=s.tolist()))
   lg=m(r['q'],r['x']);qa.append(dict(id=n,pred=lg.argmax(-1).tolist(),truth=r['y'].tolist(),prob=torch.softmax(lg,dim=-1).tolist()))
 return dict(event_queries=len(rows),event_hits=sum(x['hit'] for x in rows),mrr=float(np.mean([x['rr'] for x in rows])),qa_correct=sum(sum(a==b for a,b in zip(x['pred'],x['truth'])) for x in qa),qa_total=sum(len(x['truth']) for x in qa),events=rows,qa=qa)
def fit(mode,seed):
 torch.manual_seed(seed);rng=np.random.default_rng(seed);m=Joint();opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.02);initial={k:v.detach().clone() for k,v in m.state_dict().items()};curve=[];tic=time.perf_counter()
 for epoch in range(1,sel['epoch']+1):
  m.train();losses=[]
  order=rng.permutation(split['train'])
  for j in range(0,len(order),4):
   opt.zero_grad(set_to_none=True);ls=[]
   for n in order[j:j+4]:
    r=g[n];s,_=m.event(r);ev=-(r['target']*torch.log_softmax(s,dim=-1)).sum(-1).mean()
    qa=nn.functional.cross_entropy(m(r['q'],r['x']),r['y'])
    ls.append(ev if mode=='event_only' else qa+.3*ev)
   loss=torch.stack(ls).mean();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();losses.append(float(loss.detach()))
  if epoch in (1,5,10,sel['epoch']):curve.append(dict(epoch=epoch,loss=float(np.mean(losses))))
 max_change=max(float((v-initial[k]).abs().max()) for k,v in m.state_dict().items());assert max_change>0
 np.savez_compressed(J/f'{mode}-seed{seed}.npz',**{k:v.detach().cpu().numpy() for k,v in m.state_dict().items()})
 tr=ev_metrics(m,split['train']);dev=ev_metrics(m,split['dev'])
 return dict(seed=seed,mode=mode,train={k:v for k,v in tr.items() if k not in ('events','qa')},dev=dev,curve=curve,parameters=sum(p.numel() for p in m.parameters()),max_change=max_change,seconds=time.perf_counter()-tic)
def aggregate(runs):
 base=runs[0]['dev'];events=[];qa=[]
 for i,e in enumerate(base['events']):
  r=g[e['id']];j=r['ev_names'].index(e['label']);y=r['target'][j].numpy();s=np.mean([x['dev']['events'][i]['scores'] for x in runs],0);rank=int(np.flatnonzero(y[np.argsort(s)[::-1]]>0)[0])+1
  events.append(dict(id=e['id'],label=e['label'],hit=bool(y[s.argmax()]>0),rr=1/rank,pred_bin=int(r['bins'][s.argmax()]),target_bins=r['bins'][y>0].tolist(),gate=np.mean([x['dev']['events'][i]['gate'] for x in runs],0).tolist()))
 for i,e in enumerate(base['qa']):
  p=np.mean([x['dev']['qa'][i]['prob'] for x in runs],0);qa.append(dict(id=e['id'],pred=p.argmax(-1).tolist(),truth=e['truth']))
 return dict(event_queries=len(events),event_hits=sum(x['hit'] for x in events),mrr=float(np.mean([x['rr'] for x in events])),qa_correct=sum(sum(a==b for a,b in zip(x['pred'],x['truth'])) for x in qa),qa_total=sum(len(x['truth']) for x in qa),events=events,qa=qa)
# Fixed no-learning similarity baseline on native common embedding space, plus uniform bin expected.
base=[]
for n in split['dev']:
 r=g[n];keys=normalize(r['raw']);A=r['A'].numpy()
 for i,name in enumerate(r['ev_names']):
  y=r['target'][i].numpy();l=lv[vocab.index(name)];mod=1 if name.startswith('sound:') else 0;s=A[mod]@(keys@l)
  # Some bins lack that modality; mark unavailable, don't substitute missing evidence.
  s[A[mod].sum(-1)==0]=-np.inf;pred=int(s.argmax());order=np.argsort(s)[::-1];rank=int(np.flatnonzero(y[order]>0)[0])+1
  base.append(dict(id=n,label=name,hit=bool(y[pred]>0),rr=1/rank,uniform_expected=float((y>0).mean())))
out={'baseline':dict(queries=len(base),cosine_hits=sum(x['hit'] for x in base),mrr=float(np.mean([x['rr'] for x in base])),uniform_expected=sum(x['uniform_expected'] for x in base),rows=base),'modes':{}}
for mode in ('event_only','joint'):
 runs=[]
 for seed in (42,43,44):
  a=fit(mode,seed);runs.append(a);print(mode,seed,a['dev']['event_hits'],a['dev']['event_queries'],a['dev']['qa_correct'],a['dev']['qa_total'],a['seconds'],flush=True)
 out['modes'][mode]=dict(seeds=runs,ensemble=aggregate(runs))
(J/'results.json').write_text(json.dumps(out,indent=2))
print({k:{a:b for a,b in v['ensemble'].items() if a not in ('events','qa')} for k,v in out['modes'].items()},flush=True)
