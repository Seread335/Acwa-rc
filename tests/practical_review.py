"""Reproducible, real-data ACWA-Sense 0.4 practical review.

Run after SETUP-LINUX.sh with the project's .venv Python. Uses three pinned
public Perception Test recordings and official annotations. No generated media,
no training/tuning; source media and numerical caches stay local.
"""
import argparse,base64,contextlib,hashlib,io,json,os,pathlib,resource,statistics,struct,subprocess,sys,time,zipfile,zlib
from collections import defaultdict
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'reproduction'))
from remote_zip import Remote
import requests

BASE='https://storage.googleapis.com/dm-perception-test/zip_data/'
ARCHIVES={
 'mc_question_valid_annotations':'3f3ebb388b042e35d5c07fa6e2404d78feb63e4e477740948fc92dfc83c480ad',
 'challenge_sound_localisation_valid_annotations':'4f0e602ba8f97313aca7d84805334a73edd94fa6f56d80b945954cd32327c141',
 'challenge_action_localisation_valid_annotations':'93235a985bc9f47aa9c6d4e6ae52332424e6a4514d49ffc9de7c0dde7a1b3d85'}
# Preselected by source metadata before evaluating any output; three fresh clips
# outside the original training/DEV/reserve, with two actual event classes each.
CLIPS={
 'video_11608':('event recall','4dae619265d6f571e01f0c4bf8da683e3c09c25f5ae6df912158971b182055d4',['sound: Object:sound','action: Putting something on top of something']),
 'video_6257':('collision','2095b8204aa646f7afbabfe64a775467efb1c4221a9761548489f469278d92a1',['sound: Interaction:dropping','action: Moving object(s) around']),
 'video_2267':('spatial relations','324c371d4fc36ee872462f918513696ca71a105f2e34dd46fe9df1fa5c29fb0b',['sound: Interaction:hitting','action: Launching something'])}
GEN='1685479088600941'
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def prepare(work):
 d=work/'source';d.mkdir(exist_ok=True,parents=True)
 out={}
 for n,h in ARCHIVES.items():
  p=d/(n+'.zip')
  if not p.exists():
   r=requests.get(BASE+n+'.zip',timeout=60);r.raise_for_status();assert hashlib.sha256(r.content).hexdigest()==h
   p.write_bytes(r.content)
  assert sha(p)==h
  z=zipfile.ZipFile(p);assert z.testzip() is None
  out[n]=json.loads(z.read(z.namelist()[0]))
 need=[n for n,(_,h,_) in CLIPS.items() if not (d/(n+'.mp4')).exists() or sha(d/(n+'.mp4'))!=h]
 if need:
  url=BASE+'valid_videos.zip';r=Remote(url);assert r.gen==GEN;z=zipfile.ZipFile(r);infos=sorted(z.infolist(),key=lambda x:x.header_offset);offsets={x.filename:(infos[i+1].header_offset if i+1<len(infos) else z.start_dir) for i,x in enumerate(infos)};by={pathlib.Path(x.filename).stem:x for x in infos if x.filename.endswith('.mp4')}
  for n in need:
   i=by[n];a=i.header_offset;b=offsets[i.filename]-1
   for j in range(2):
    rr=requests.get(url,params={'generation':r.gen,'range_key':f'{a}-{b}-sense04-practical-{j}'},headers={'Range':f'bytes={a}-{b}','If-Match':r.etag},timeout=(30,120))
    assert rr.status_code==206 and rr.headers['content-range']==f'bytes {a}-{b}/{r.size}' and rr.headers['etag']==r.etag and rr.headers['x-goog-generation']==r.gen
    raw=rr.content;assert raw[:4]==b'PK\x03\x04'
    name_len,extra_len=struct.unpack('<4s5H3I2H',raw[:30])[-2:];ofs=30+name_len+extra_len;assert raw[30:30+name_len].decode()==i.filename
    comp=raw[ofs:ofs+i.compress_size]
    if i.compress_type==0:data=comp
    elif i.compress_type==8:data=zlib.decompress(comp,-15)
    else:
     dec=zipfile._get_decompressor(i.compress_type);data=dec.decompress(comp)
     if hasattr(dec,'flush'):data+=dec.flush()
    assert len(data)==i.file_size and zlib.crc32(data)&0xffffffff==i.CRC and hashlib.sha256(data).hexdigest()==CLIPS[n][1]
    if j==0:(d/(n+'.mp4')).write_bytes(data)
 for n,(_,h,_) in CLIPS.items():assert sha(d/(n+'.mp4'))==h
 mc=out['mc_question_valid_annotations'];snd=out['challenge_sound_localisation_valid_annotations'];act=out['challenge_action_localisation_valid_annotations']
 questions={};truth={}
 for n,(tag,h,labels) in CLIPS.items():
  questions[n]=[dict(id=q['id'],question=q['question'],options=q['options']) for q in mc[n]['mc_question']]
  r={}
  for l in labels:
   kind,name=l.split(': ',1);src=snd[n]['sound_localisation'] if kind=='sound' else act[n]['action_localisation'];r[l]=[[a/1e6,b/1e6] for x in src if x['label']==name for a,b in [x['timestamps']]]
   assert r[l],l
  truth[n]=dict(correct={str(q['id']):q['answer_id'] for q in mc[n]['mc_question']},events=r)
 return d,questions,truth
def parse_json_output(s,required):
 decoder=json.JSONDecoder()
 for i,l in enumerate(s.splitlines()):
  if not l.startswith('{'):continue
  try:q,_=decoder.raw_decode('\n'.join(s.splitlines()[i:]))
  except json.JSONDecodeError:continue
  if isinstance(q,dict) and required in q:return q
 raise ValueError('Expected output missing: '+required)
def cold(args,key,work,required):
 st=time.perf_counter();p=subprocess.run([sys.executable,str(ROOT/'reviewer_cli.py'),*args],cwd=ROOT,capture_output=True,text=True)
 sec=time.perf_counter()-st;(work/(key+'.log')).write_text(p.stdout+'\nSTDERR:\n'+p.stderr)
 if p.returncode!=0:return dict(status='failed',returncode=p.returncode,seconds=sec,error=p.stderr[-1000:])
 try:result=parse_json_output(p.stdout,required)
 except ValueError as e:return dict(status='failed',seconds=sec,error=str(e))
 return dict(status='ok',seconds=sec,result=result,peak_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
def warm_worker(work):
 import reviewer_cli as r
 # Public entry point unchanged. Only amortize the model load inside the test
 # harness, not a feature advertised for the stand-alone CLI.
 orig=r.load_model;holder=[]
 def cached():
  if not holder:holder.append(orig())
  return holder[0]
 r.load_model=cached
 cmds=json.load(open(work/'warm-commands.json'));results={}
 for key,args,required in cmds:
  st=time.perf_counter();out=io.StringIO()
  try:
   sys.argv=['reviewer_cli.py',*args]
   with contextlib.redirect_stdout(out),contextlib.redirect_stderr(out):r.main()
   result=parse_json_output(out.getvalue(),required);rr=dict(status='ok',seconds=time.perf_counter()-st,result=result,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  except (Exception,SystemExit) as ex:rr=dict(status='failed',seconds=time.perf_counter()-st,error=repr(ex))
  (work/(key+'.log')).write_text(out.getvalue());results[key]=rr;(work/'warm-results.json').write_text(json.dumps(results,indent=2));print(key,rr['status'],round(rr['seconds'],3),flush=True)
def main(work):
 work.mkdir(parents=True,exist_ok=True);sources,questions,truth=prepare(work);ids=list(CLIPS);first=ids[0];cache={n:str((work/'memory'/n).resolve()) for n in ids}
 # One actual cold CLI ingest and one actual cold comparison; then warm runner
 # executes the remaining identical public command functions while reusing base.
 results={}
 r= cold(['ingest','--video',str(sources/(first+'.mp4')),'--cache',cache[first]],'ingest-'+first,work,'source_sha256');results['ingest-'+first]=r
 def cmp(n,q):return ['compare','--cache',cache[n],'--question',q['question'],'--choices',*q['options']]
 f=questions[first][0];results['compare-'+first+'-'+str(f['id'])]=cold(cmp(first,f),'compare-'+first+'-'+str(f['id']),work,'acwa_joint')
 (work/'cold-results.json').write_text(json.dumps(results,indent=2))
 cmds=[('ingest-'+n,['ingest','--video',str(sources/(n+'.mp4')),'--cache',cache[n]],'source_sha256') for n in ids[1:]]
 cmds += [('compare-'+n+'-'+str(q['id']),cmp(n,q),'acwa_joint') for n in ids for q in questions[n] if not(n==first and q['id']==f['id'])]
 (work/'warm-commands.json').write_text(json.dumps(cmds,indent=2))
 p=subprocess.run([sys.executable,__file__,'--workdir',str(work),'--worker'],cwd=ROOT)
 if (work/'warm-results.json').exists():results.update(json.load(open(work/'warm-results.json')))
 for n in ids:
  for j,l in enumerate(CLIPS[n][2]):results[f'search-{n}-{j}']=cold(['search','--cache',cache[n],'--event',l],f'search-{n}-{j}',work,'status')
 results['unknown']=cold(['search','--cache',cache[first],'--event','action: not in the supported ontology'],'unknown',work,'status')
 # Score only official answers / intervals, and disclose all failed operations.
 correct=defaultdict(int);hits=0;qa_n=sum(len(questions[n]) for n in ids);event_n=sum(len(CLIPS[n][2]) for n in ids);details=[]
 for n in ids:
  for q in questions[n]:
   k=f"compare-{n}-{q['id']}";r=results.get(k,{});row={'clip':n,'question_id':q['id'],'status':r.get('status','missing')}
   if r.get('status')=='ok':
    for mode in ('acwa_joint','learned_text_control','omni_native'):
     pred=int(max(range(3),key=lambda i:r['result'][mode]['scores'][i]));hit=pred==truth[n]['correct'][str(q['id'])];correct[mode]+=hit;row[mode]=dict(prediction=pred,correct=hit)
   details.append(row)
  for j,l in enumerate(CLIPS[n][2]):
   r=results.get(f'search-{n}-{j}',{});hit=False;top=None
   if r.get('status')=='ok' and r['result']['status']=='ranked':
    top=r['result']['time_bins'][0];hit=any(min(top['end_s'],b)>max(top['start_s'],a) for a,b in truth[n]['events'][l])
   hits+=hit;details.append(dict(clip=n,label=l,top_interval=top,correct=hit))
 good=lambda k:results.get(k,{}).get('status')=='ok'
 ingestion_ok=all(good('ingest-'+n) and results['ingest-'+n]['result']['source_sha256']==CLIPS[n][1] for n in ids)
 search_ok=all(good(f'search-{n}-{j}') and results[f'search-{n}-{j}']['result']['status']=='ranked' for n in ids for j in range(len(CLIPS[n][2]))) and good('unknown') and results['unknown']['result']['status']=='unknown_label'
 compare_ok=all(good(f"compare-{n}-{q['id']}") for n in ids for q in questions[n])
 search_times=[v['seconds'] for k,v in results.items() if k.startswith('search-') and v.get('status')=='ok']
 warm_times=[v['seconds'] for k,v in results.items() if k.startswith('compare-') and k!='compare-'+first+'-'+str(f['id']) and v.get('status')=='ok']
 median=lambda x:statistics.median(x) if x else None
 peak=max([v.get('peak_rss_kib',0) for v in results.values()]+[resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss])
 cold_s=results.get('ingest-'+first,{}).get('seconds',float('inf'))
 # Locked before predictions: 65 accuracy, 15 workflow, 20 CPU usability.
 rub=dict(qa=40*correct['acwa_joint']/qa_n,event=25*hits/event_n,ingest=5*ingestion_ok,search=5*search_ok,compare=5*compare_ok,cold_ingest=5*(ingestion_ok and cold_s<=90),cached_search=5*(search_ok and median(search_times) is not None and median(search_times)<=3),warm_compare=5*(compare_ok and median(warm_times) is not None and median(warm_times)<=20),memory=5*(ingestion_ok and compare_ok and peak<=12*1024*1024))
 report=dict(source='Perception Test, actual official clips and annotations; internal illustrative sample, not official leaderboard',quality_score=sum(rub.values()),score_rubric=rub,qa_total=qa_n,qa_correct=dict(correct),event_total=event_n,event_hits=hits,cold_ingest_s=cold_s,median_cached_search_s=median(search_times),median_warm_compare_s=median(warm_times),peak_rss_kib=peak,workflow=dict(ingest=ingestion_ok,search=search_ok,compare=compare_ok),results=results,details=details)
 (work/'practical-report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ('results','details')},indent=2));print('Full report:',work/'practical-report.json')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workdir',default='cache/practical-review');p.add_argument('--worker',action='store_true');a=p.parse_args();work=pathlib.Path(a.workdir).resolve();os.chdir(ROOT)
 if a.worker:warm_worker(work)
 else:main(work)
