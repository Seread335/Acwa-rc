import json,zipfile,pathlib,hashlib,re,base64,collections
D=pathlib.Path('data')
def annotations(stem):
 p=D/(stem+'.zip'); raw=p.read_bytes();hdr=(D/(stem+'.headers')).read_text()
 md5=re.findall(r'x-goog-hash: md5=([^\r\n]+)',hdr)[-1];assert base64.b64encode(hashlib.md5(raw).digest()).decode()==md5
 z=zipfile.ZipFile(p);assert z.testzip() is None
 print(stem,len(raw),hashlib.sha256(raw).hexdigest(),'publisher MD5 + CRC verified')
 return json.loads(z.read(z.namelist()[0]))
mc={s:annotations('mc_question_'+s+'_annotations') for s in ('train','valid')}
sound={'train':annotations('sound_localisation_train_annotations'),'valid':annotations('challenge_sound_localisation_valid_annotations')}
cuts={s:json.load(open(D/('cut_frame_mapping_'+s+'.json'))) for s in ('train','valid')}
excluded=set()
for s in ('train','valid'):excluded.update((D/('point_tracking_'+s+'_id_list.csv')).read_text().strip().split(','))
excluded.update(['video_10993','video_2564','video_874','video_3501','video_6860','video_9253','video_8241','video_1580','video_472','video_9901','video_10140','video_4142','video_6070','video_8144'])
tags=['event recall','object permanence','collision','action counting','sequencing','spatial relations','state recognition','action recognition']
salt='ACWA-native-learn-v1-20261230'
def choices(split,role,n_each):
 out=[]
 for round_ in range(n_each):
  for tag in tags:
   candidates=[]
   for k,v in mc[split].items():
    t=v['metadata'];dur=t['num_frames']/t['frame_rate']
    if k in excluded or k not in sound[split] or t.get('is_cup_game') or cuts[split].get(k,-1)>=0 or not 7<=dur<=23:continue
    if not any(tag in q.get('tag',[]) for q in v['mc_question']):continue
    if not sound[split][k]['sound_localisation']:continue
    candidates.append(k)
   assert candidates,(role,tag,round_)
   k=min(candidates,key=lambda k:hashlib.sha256((salt+role+tag+k).encode()).hexdigest())
   excluded.add(k);out.append(dict(id=k,split=split,role=role,selection_tag=tag,round=round_,duration=mc[split][k]['metadata']['num_frames']/mc[split][k]['metadata']['frame_rate']))
 return out
rows=choices('train','train',6)+choices('valid','dev',2)+choices('valid','reserve',2)
q={};answer={}
for row in rows:
 if row['role']=='reserve':continue
 k,s=row['id'],row['split'];vv=mc[s][k];q[k]=dict(metadata=vv['metadata'],role=row['role'],selection_tag=row['selection_tag'],questions=[{a:b for a,b in x.items() if a!='answer_id'} for x in vv['mc_question']])
 answer[k]=dict(correct={x['id']:x['answer_id'] for x in vv['mc_question']},sound=sound[s][k]['sound_localisation'])
scope=dict(salt=salt,tags=tags,selection_rule='metadata only fixed hash; no cup game/cut frame, 7-23s, annotated actual sound and target question tag, excluded every prior known MC/sample and point tracking train+valid IDs; official train and valid separate, no participant-level claims; reserve metadata IDs selected but no media/answers accessed for evaluation',rows=rows)
for n,x in [('scope.json',scope),('questions.json',q),('labels.locked.json',answer)]: (D/n).write_text(json.dumps(x,indent=2))
for role in ('train','dev','reserve'):
 rr=[x for x in rows if x['role']==role];print(role,len(rr),sum(x['duration'] for x in rr),sum(len(q[x['id']]['questions']) for x in rr if x['id'] in q),[x['id'] for x in rr])
