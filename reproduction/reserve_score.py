import json,pathlib,numpy as np,torch,collections,hashlib,subprocess
from sklearn.preprocessing import normalize
from learned_cli import query
from ground_cli import project
from joint_model import JointMemory
torch.set_num_threads(3)
R=pathlib.Path('reserve');T=R/'tokens';D=R/'data';P=pathlib.Path('learned');J=pathlib.Path('joint');pre=np.load(P/'train_only_pca.npz');ont=np.load(J/'ontology_pca.npz');vocab=ont['labels'].tolist();lv=normalize(ont['raw_embeddings']);lf=np.clip(((lv-ont['mean'])@ont['components'].T)/np.maximum(np.sqrt(ont['variance']),1e-4),-8,8).astype(np.float32)
hidden=json.load(open(P/'selection.lock.json'))['selected']['attention']['hidden'];qs=json.load(open(D/'questions.json'));refs=json.load(open(D/'events.raw.json'));rows=json.load(open(D/'scope.json'))['rows']
models={}
for mode in ('joint','event_only'):
 models[mode]=[]
 for seed in (42,43,44):
  m=JointMemory(128,hidden,lf.shape[-1]).eval();w=np.load(J/f'{mode}-seed{seed}.npz');m.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files},strict=True);models[mode].append(m)
# Score all known ontology candidates regardless of actual interval target.
pred={};true_events={}
with torch.inference_mode():
 for row in rows:
  n=row['id'];path=T/n/'memory.npz';z=np.load(path);loc=z['location'];dur=json.load(open(T/n/'manifest.json'))['video_duration'];x=project(z['memory'],pre,'memory');q=project(z['text'].reshape(-1,2048),pre,'text').reshape(len(z['text']),3,-1);tm=np.clip(loc[:,1]/dur,0,1);feat=np.stack([loc[:,0]==0,loc[:,0]==1,tm,np.sin(np.pi*tm),np.cos(np.pi*tm),loc[:,2],loc[:,3]],axis=-1).astype(np.float32);bins=np.floor(loc[:,1]/2).astype(int);ub=np.unique(bins);A=np.zeros((2,len(ub),len(loc)),np.float32)
  for j,b in enumerate(ub):
   for mod in (0,1):
    ii=(bins==b)&(loc[:,0]==mod)
    if ii.any():A[mod,j,ii]=1/ii.sum()
  r=dict(x=torch.from_numpy(np.concatenate([x,feat],1)),q=torch.from_numpy(q),A=torch.from_numpy(A),ev=torch.from_numpy(lf))
  qa={k:[query(path,i,dur,P,k)['option'] for i in range(len(q))] for k in ('text','mean','last','attention','attention_video','attention_audio')}
  events={}
  for mode,ms in models.items():
   probs=[];evp=[];gates=[]
   for m in ms:
    probs.append(torch.softmax(m(r['q'],r['x']),dim=-1).numpy());v,g=m.event(r);evp.append(torch.softmax(v,dim=-1).numpy());gates.append(g.numpy())
   qa[mode]=np.mean(probs,0).argmax(-1).tolist();qa[mode+'_seeds']=[p.argmax(-1).tolist() for p in probs]
   events[mode]=dict(prob=np.mean(evp,0).tolist(),seeds=np.array(evp).tolist(),gate=np.mean(gates,0).tolist())
  keys=normalize(z['memory']);cos=np.stack([A[1 if label.startswith('sound:') else 0]@(keys@lv[i]) for i,label in enumerate(vocab)]);valid=np.stack([A[1 if label.startswith('sound:') else 0].sum(-1)>0 for label in vocab]);cos[~valid]=-1e9
  events['cosine']=dict(prob=cos.tolist())
  pred[n]=dict(qa=qa,events=events,bins=ub.tolist(),duration=dur,question_ids=z['question_ids'].tolist())
(R/'learned-predictions.json').write_text(json.dumps(pred));print('locked learned output',hashlib.sha256((R/'learned-predictions.json').read_bytes()).hexdigest())
for n,p in pred.items():
 d=collections.defaultdict(list)
 for kind,arr in refs[n].items():
  for ev in arr:
   a,b=[v/1e6 for v in ev['timestamps']];a=max(0,a);b=min(p['duration'],b)
   if b>a:d[kind+': '+ev['label']].append([a,b])
 true_events[n]=dict(role='reserve',duration=p['duration'],events=dict(d))
(R/'events.json').write_text(json.dumps(true_events,indent=2))
labels=json.load(open(D/'labels.locked.json'));qa_count=collections.Counter();event_stats=collections.defaultdict(list);unknown=[];q_total=0;coverage=0
for n,p in pred.items():
 y=[labels[n]['correct'][str(i)] for i in p['question_ids']];q_total+=len(y)
 for k,v in p['qa'].items():
  if k.endswith('_seeds'):
   for i,vs in enumerate(v):qa_count[k+str(i)]+=sum(a==b for a,b in zip(vs,y))
  else:qa_count[k]+=sum(a==b for a,b in zip(v,y))
 stock=json.load(open(R/'stock'/f'{n}.json'))
 for mode,s in stock.items():
  # actual format checked below
  v=s['answers'];qa_count['stock_'+mode]+=sum(int(a['option'])==b for a,b in zip(v,y))
 for l,iv in true_events[n]['events'].items():
  if l not in vocab:unknown.append((n,l));continue
  ub=np.array(p['bins']);y=np.array([sum(max(0,min(2*(b+1),hi,p['duration'])-max(2*b,lo)) for lo,hi in iv) for b in ub])
  if y.sum()<=0:unknown.append((n,l));continue
  coverage+=1;i=vocab.index(l)
  for k,v in p['events'].items():
   def score(s,key):
    order=np.argsort(s)[::-1];rank=int(np.flatnonzero(y[order]>0)[0])+1;event_stats[key].append(dict(id=n,label=l,hit=bool(y[order[0]]>0),rr=1/rank,pred_bin=int(ub[order[0]]),target_bins=ub[y>0].tolist()))
   score(v['prob'][i],k)
   for j,s in enumerate(v.get('seeds',[])):score(s[i],k+'_seed'+str(j))
summary=dict(qa_total=q_total,qa=dict(qa_count),event_queries=coverage,unknown=unknown,events={k:dict(hits=sum(x['hit'] for x in v),mrr=float(np.mean([x['rr'] for x in v])),action_hits=sum(x['hit'] for x in v if x['label'].startswith('action')),sound_hits=sum(x['hit'] for x in v if x['label'].startswith('sound')),rows=v) for k,v in event_stats.items()})
(R/'results.json').write_text(json.dumps(summary,indent=2));print({**summary,'events':{k:{a:b for a,b in v.items() if a!='rows'} for k,v in summary['events'].items()}})
