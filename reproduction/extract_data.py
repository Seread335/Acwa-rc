import pathlib,sys,os,json,hashlib,time,resource,numpy as np,torch
ROOT=pathlib.Path(__file__).resolve().parent
OMNI=ROOT.parent/'omni_research'
sys.path.insert(0,str(OMNI));os.chdir(OMNI)
from native_input import decode,process
from native_memory import encode,formatq,eval_mode
from load_native import load
from transformers import Qwen2_5OmniProcessor
D=ROOT/'data';O=ROOT/'tokens';O.mkdir(exist_ok=True)
def sha_file(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
@torch.inference_mode()
def text_features(m,p,questions):
 # Real official questions and candidates, independent of letter position and answer labels.
 texts=[q['question']+'\nCandidate answer: '+a for q in questions for a in q['options']]
 v=[]
 for j in range(0,len(texts),12):
  batch=p.tokenizer(texts[j:j+12],return_tensors='pt',padding=True,truncation=True,max_length=192,padding_side='right')
  ids=batch.input_ids;mask=batch.attention_mask;pos=(mask.cumsum(-1)-1).clamp_min(0).unsqueeze(0).expand(3,-1,-1)
  h=m.model(inputs_embeds=m.get_input_embeddings()(ids),position_ids=pos,attention_mask=mask,use_cache=False,return_dict=True).last_hidden_state
  # Last non-padding contextual representation and mean of actual tokens; no labels used.
  vec=h[torch.arange(len(ids)),mask.sum(-1)-1].float()
  v.append(vec.cpu().numpy())
 return np.concatenate(v).reshape(len(questions),3,-1)
def pool_features(s,x,d):
 # Native visual grid already restored by official vision encoder. Preserve local spatial regions plus temporal sequence.
 g=x['video_grid_thw'][0].tolist();T,H,W=int(g[0]),int(g[1])//2,int(g[2])//2
 v=s['video'].float().numpy().reshape(T,H,W,-1);a=s['audio'].float().numpy()
 rows=[];loc=[]
 for i in range(T):
  for ri,ys in enumerate(np.array_split(np.arange(H),2)):
   for ci,xs in enumerate(np.array_split(np.arange(W),2)):
    if len(ys)==0 or len(xs)==0:continue
    rows.append(v[i][np.ix_(ys,xs)].mean(axis=(0,1)))
    loc.append([0,float(i*2+1),ri,ci])
 for i in range(0,len(a),50):
  rows.append(a[i:i+50].mean(0));loc.append([1,(i+len(a[i:i+50])/2)/25.,-1,-1])
 # Stable order by model-coordinate time; audio token seconds approximate official positions at 25/s.
 order=np.argsort(np.array(loc)[:,1],kind='stable')
 return np.stack(rows)[order],np.array(loc,np.float32)[order]
def go(row,m,p,questions):
 n=row['id'];f=D/(n+'.mp4');receipt=D/(n+'.verified.json')
 if not receipt.exists():return False
 rec=json.load(open(receipt));assert sha_file(f)==rec['sha256']
 out=O/n;out.mkdir(exist_ok=True)
 if (out/'manifest.json').exists():return True
 t=time.perf_counter()
 try:d=decode(f)
 except ValueError as e:
  (out/'excluded.json').write_text(json.dumps(dict(id=n,reason=str(e))));print('EXCLUDED',n,repr(e),flush=True);return True
 q=questions[n]['questions'];x=process(p,d,formatq(q[0]),'combined')
 sens,enc=encode(m,x);mem,loc=pool_features(sens,x,d)
 qvec=text_features(m,p,q)
 # BF16 exact bit patterns, raw tokens for future replay; compact float32 spatial/temporal summaries for learning.
 rawv=sens['video'].to(torch.bfloat16).view(torch.uint16).numpy()
 rawa=sens['audio'].to(torch.bfloat16).view(torch.uint16).numpy()
 np.savez_compressed(out/'native.npz',video_bf16_bits=rawv,audio_bf16_bits=rawa,video_grid_thw=x['video_grid_thw'].numpy(),video_second_per_grid=x['video_second_per_grid'].numpy(),feature_attention_mask=x['feature_attention_mask'].numpy(),frame_pts=np.array(d['times']),frame_indices=np.array(d['frame_indices']))
 np.savez_compressed(out/'memory.npz',memory=mem.astype(np.float32),location=loc,text=qvec.astype(np.float32),question_ids=np.array([a['id'] for a in q],dtype=np.int32))
 result=dict(id=n,role=row['role'],selection_tag=row['selection_tag'],source_sha256=rec['sha256'],waveform_sha256=d['waveform_sha256'],native_decoded_frames=d['native_decoded_frames'],frame_indices=d['frame_indices'],frame_pts=d['times'],pixel_sha256=d['pixel_sha256'],audio_samples=d['audio_samples'],video_duration=d['video_duration'],audio_start_relative_video=d['audio_start_relative_video'],video_native_tokens=len(rawv),audio_native_tokens=len(rawa),memory_tokens=len(mem),questions=len(q),encoder_s=enc,total_extraction_s=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,native_sha256=sha_file(out/'native.npz'),memory_sha256=sha_file(out/'memory.npz'),explicit_q_labels_loaded=False)
 (out/'manifest.json').write_text(json.dumps(result,indent=2))
 print('EXTRACTED',n,row['role'],len(q),len(rawv),len(rawa),len(mem),round(result['total_extraction_s'],2),flush=True)
 return True
if __name__=='__main__':
 q=json.load(open(D/'questions.json'));scope=json.load(open(D/'scope.json'));train=[r for r in scope['rows'] if r['role']=='train'];dev=[r for r in scope['rows'] if r['role']=='dev']
 order=train[:24]+dev+train[24:]
 # Verify exact publisher source weights before loading. Data extraction never opens labels.locked.
 expected={'model-00001-of-00003.safetensors':'349972cebff443030e9e96e1e930d7230979c6961cf046fa29fc580e4bcf49a6','model-00002-of-00003.safetensors':'b29a76dfefb3aa33a5bd0faa19c681d039a44de57223653ea0e933df728c6d8c'}
 for n,h in expected.items():assert sha_file(OMNI/'model'/n)==h
 print('verified base two official shard hashes',flush=True)
 p=Qwen2_5OmniProcessor.from_pretrained('model',local_files_only=True);m=load()
 for row in order:
  for j in range(180):
   if go(row,m,p,q):break
   time.sleep(2)
  else:print('SOURCE TIMEOUT',row['id'],flush=True)
