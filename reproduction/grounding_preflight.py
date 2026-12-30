"""Prepare actual source annotation temporal grounding targets, no training or score yet."""
import pathlib,json,zipfile,re,hashlib,base64,collections,numpy as np,torch
from transformers import AutoTokenizer
from safetensors import safe_open
D=pathlib.Path('data');O=pathlib.Path('tokens');G=pathlib.Path('grounding');G.mkdir(exist_ok=True)
def read(stem):
 p=D/(stem+'.zip');raw=p.read_bytes();h=(D/(stem+'.headers')).read_text();md5=re.findall(r'x-goog-hash: md5=([^\r\n]+)',h)[-1]
 assert base64.b64encode(hashlib.md5(raw).digest()).decode()==md5
 z=zipfile.ZipFile(p);assert z.testzip() is None;print(stem,hashlib.sha256(raw).hexdigest())
 return json.loads(z.read(z.namelist()[0]))
act={'train':read('action_localisation_train_annotations'),'valid':read('challenge_action_localisation_valid_annotations')}
snd={'train':read('sound_localisation_train_annotations'),'valid':read('challenge_sound_localisation_valid_annotations')}
scope=json.load(open(D/'scope.json'));rows={};vocab=set()
for r in scope['rows']:
 if r['role']=='reserve':continue
 n,s=r['id'],r['split'];man=json.load(open(O/n/'manifest.json'));d=collections.defaultdict(list)
 for kind,arr in [('action',act[s][n]['action_localisation'] if n in act[s] else []),('sound',snd[s][n]['sound_localisation'] if n in snd[s] else [])]:
  for ev in arr:
   a,b=[v/1e6 for v in ev['timestamps']];a=max(0,a);b=min(man['video_duration'],b)
   if b<=a:continue
   key=kind+': '+ev['label'];d[key].append([a,b])
   if r['role']=='train':vocab.add(key)
 rows[n]=dict(role=r['role'],duration=man['video_duration'],events=dict(d))
vocab=sorted(vocab)
# Actual frozen Qwen word embedding rows for ontology labels: no synthetic embeddings, no contextual language generation.
tok=AutoTokenizer.from_pretrained('../omni_research/model',local_files_only=True)
f='../omni_research/model/model-00001-of-00003.safetensors'
vec=[];ids=[]
with safe_open(f,framework='pt',device='cpu') as s:
 emb=s.get_slice('thinker.model.embed_tokens.weight')
 for l in vocab:
  ii=tok.encode(l,add_special_tokens=False);ids.append(ii);a=torch.cat([emb[i:i+1].float() for i in ii],0);v=a.mean(0).numpy();vec.append(v)
np.savez_compressed(G/'train_ontology_embeddings.npz',embeddings=np.stack(vec),labels=np.array(vocab))
(G/'events.json').write_text(json.dumps(rows,indent=2));(G/'ontology_token_ids.json').write_text(json.dumps(dict(zip(vocab,ids)),indent=2))
for role in ['train','dev']:
 rr=[v for v in rows.values() if v['role']==role]
 print(role,'groups',len(rr),'label_queries',sum(len(x['events']) for x in rr),'actual_events',sum(len(a) for x in rr for a in x['events'].values()),'covered_ontology_queries',sum(l in vocab for x in rr for l in x['events']))
print('train label ontology',len(vocab),'actual frozen text embeddings',np.stack(vec).shape)
