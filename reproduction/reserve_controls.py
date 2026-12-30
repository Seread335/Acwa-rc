"""Additional posthoc diagnostic controls, fixed alpha/bandwidth, no DEV tuning."""
import json,pathlib,numpy as np,subprocess,collections
from sklearn.preprocessing import normalize
from sklearn.linear_model import Ridge
D=pathlib.Path('data');T=pathlib.Path('tokens');G=pathlib.Path('grounding');R=pathlib.Path('learned');J=pathlib.Path('joint')
split=json.load(open(R/'train-split.lock.json'));events=json.load(open(G/'events.json'));events.update(json.load(open('reserve/events.json')));split['dev']=[r['id'] for r in json.load(open('reserve/data/scope.json'))['rows']];ont=np.load(G/'train_ontology_embeddings.npz');vocab=ont['labels'].tolist();lv=normalize(ont['embeddings']);pca=np.load(R/'train_only_pca.npz')
def proj(x):
 a=(normalize(x)-pca['memory_mean'])@pca['memory_components'].T
 return np.clip(a/np.maximum(np.sqrt(pca['memory_variance']),1e-4),-8,8)
priors=collections.defaultdict(list)
for n in split['train']:
 r=events[n]
 for l,iv in r['events'].items():priors[l].extend((a+b)/2/r['duration'] for a,b in iv)
def records(n):
 r=events[n];z=np.load((pathlib.Path('reserve/tokens') if r['role']=='reserve' else T)/n/'memory.npz');loc=z['location'];raw=normalize(z['memory']);x=proj(z['memory']);bins=np.floor(loc[:,1]/2).astype(int);ub=np.unique(bins);B=len(ub)
 wave=np.frombuffer(subprocess.check_output(['ffmpeg','-v','error','-i',str((pathlib.Path('reserve/data') if r['role']=='reserve' else D)/(n+'.mp4')),'-map','0:a:0','-ar','16000','-ac','1','-f','f32le','-']),'<f4')
 vr=[];ar=[];vx=[];ax=[];rms=[]
 for b in ub:
  for m,rs,xs in [(0,vr,vx),(1,ar,ax)]:
   ii=(bins==b)&(loc[:,0]==m);rs.append(raw[ii].mean(0) if ii.any() else np.zeros(raw.shape[1]));xs.append(x[ii].mean(0) if ii.any() else np.zeros(x.shape[1]))
  w=wave[int(b*2*16000):min(len(wave),int((b+1)*2*16000))];rms.append(float(np.sqrt(np.mean(w*w))) if len(w) else 0)
 vr=normalize(np.stack(vr));ar=normalize(np.stack(ar));vx=np.stack(vx);ax=np.stack(ax);rms=np.array(rms);motion=np.r_[0.,1-np.sum(vr[1:]*vr[:-1],axis=1)]
 t=np.minimum((ub*2+1)/r['duration'],1)
 for l,iv in r['events'].items():
  if l not in vocab:continue
  y=np.array([sum(max(0,min(2*(b+1),hi,r['duration'])-max(2*b,lo)) for lo,hi in iv) for b in ub]); 
  if y.sum()<=0:continue
  i=vocab.index(l);q=lv[i];vc=vr@q;ac=ar@q
  prior=np.mean(np.exp(-.5*((t[:,None]-np.asarray(priors[l])[None,:])/.15)**2),axis=1)
  activity=rms if l.startswith('sound') else motion
  # Ordinary supervised ridge over local pooled features, class one-hot, time priors and cosine/audio/motion cues.
  # Label×visual/audio feature interactions give a conventional class-specific linear retrieval model.
  one=np.zeros(len(vocab));one[i]=1
  base=np.concatenate([vx,ax,np.stack([t,vc,ac,rms,motion,prior],1)],axis=1)
  feats=np.concatenate([base,np.broadcast_to(one,(B,len(one))),np.einsum('bi,j->bij',base,one).reshape(B,-1)],axis=1)
  yield dict(id=n,label=l,bins=ub,y=y/y.sum(),X=feats,prior=prior,activity=activity)
tr=[x for n in split['train'] for x in records(n)]
X=np.concatenate([x['X'] for x in tr]);y=np.concatenate([x['y'] for x in tr]);w=np.concatenate([np.full(len(x['y']),1/len(x['y'])) for x in tr])
reg=Ridge(alpha=10,solver='lsqr',tol=1e-4).fit(X,y,sample_weight=w)
rows=[]
for n in split['dev']:
 for x in records(n):
  y=x['y'];ss={'class_time_prior':x['prior'],'activity_rms_or_change':x['activity'],'ridge':reg.predict(x['X'])}
  row=dict(id=n,label=x['label'])
  for k,v in ss.items():
   order=np.argsort(v)[::-1];i=int(order[0]);rank=int(np.flatnonzero(y[order]>0)[0])+1;row[k]=dict(hit=bool(y[i]>0),rr=1/rank,pred_bin=int(x['bins'][i]))
  rows.append(row)
out={'train_queries':len(tr),'dev_queries':len(rows),'rows':rows}
for k in ('class_time_prior','activity_rms_or_change','ridge'):
 out[k]=dict(hits=sum(x[k]['hit'] for x in rows),mrr=float(np.mean([x[k]['rr'] for x in rows])))
(pathlib.Path('reserve')/'ground-controls.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items() if k!='rows'})
