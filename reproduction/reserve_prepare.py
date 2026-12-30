import pathlib,json,zipfile,hashlib,re,base64
D=pathlib.Path('data');R=pathlib.Path('reserve/data')
def read(stem):
 p=D/(stem+'.zip');raw=p.read_bytes();h=(D/(stem+'.headers')).read_text();md5=re.findall(r'x-goog-hash: md5=([^\r\n]+)',h)[-1];assert base64.b64encode(hashlib.md5(raw).digest()).decode()==md5
 z=zipfile.ZipFile(p);assert z.testzip() is None;print(stem,hashlib.sha256(raw).hexdigest());return json.loads(z.read(z.namelist()[0]))
rows=[r for r in json.load(open(D/'scope.json'))['rows'] if r['role']=='reserve'];assert len(rows)==16
mc=read('mc_question_valid_annotations');act=read('challenge_action_localisation_valid_annotations');snd=read('challenge_sound_localisation_valid_annotations')
q={};a={};e={}
for r in rows:
 n=r['id'];v=mc[n];q[n]=dict(metadata=v['metadata'],role='reserve',selection_tag=r['selection_tag'],questions=[{k:x for k,x in a.items() if k!='answer_id'} for a in v['mc_question']]);a[n]=dict(correct={x['id']:x['answer_id'] for x in v['mc_question']})
 e[n]={'action':act.get(n,{}).get('action_localisation',[]),'sound':snd.get(n,{}).get('sound_localisation',[])}
for n,x in [('questions.json',q),('labels.locked.json',a),('events.raw.json',e),('scope.json',{'rows':rows})]:(R/n).write_text(json.dumps(x,indent=2))
print('reserve',len(rows),[r['id'] for r in rows],sum(len(v['questions']) for v in q.values()))
