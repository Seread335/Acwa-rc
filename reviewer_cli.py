"""One local, actual audiovisual clip -> frozen native tokens -> ACWA memory + comparison.
Research preview, not a calibrated detector or a general 3D model.
"""
import argparse,pathlib,json,hashlib,time,sys
import numpy as np
import torch
from ground_cli import find,project
from review_cli import pool_native
from learned_cli import query
from joint_model import JointMemory

ROOT=pathlib.Path(__file__).resolve().parent
def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load_model():
 from transformers import Qwen2_5OmniProcessor
 from load_native import load
 return load(),Qwen2_5OmniProcessor.from_pretrained('model',local_files_only=True)
def verify(cache,name,meta):
 p=cache/name
 if digest(p)!=meta['files'][name]:raise ValueError('Cache integrity check failed: '+name)
 return p
@torch.inference_mode()
def question_features(m,p,question,choices):
 # Identical candidate contextualization, frozen model and token cap as training.
 texts=[question+'\nCandidate answer: '+a for a in choices]
 batch=p.tokenizer(texts,return_tensors='pt',padding=True,truncation=True,max_length=192,padding_side='right')
 ids=batch.input_ids;mask=batch.attention_mask;pos=(mask.cumsum(-1)-1).clamp_min(0).unsqueeze(0).expand(3,-1,-1)
 h=m.model(inputs_embeds=m.get_input_embeddings()(ids),position_ids=pos,attention_mask=mask,use_cache=False,return_dict=True).last_hidden_state
 return h[torch.arange(len(ids)),mask.sum(-1)-1].float().cpu().numpy()[None]
@torch.inference_mode()
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('command',choices=['ingest','search','compare','list-events']);ap.add_argument('--video');ap.add_argument('--cache');ap.add_argument('--event');ap.add_argument('--question');ap.add_argument('--choices',nargs=3)
 a=ap.parse_args()
 if a.command=='list-events':
  print('\n'.join(np.load(ROOT/'joint/ontology_pca.npz')['labels'].tolist()));return
 if not a.cache:ap.error('--cache required')
 cache=pathlib.Path(a.cache).resolve();cache.mkdir(parents=True,exist_ok=True)
 if a.command=='ingest':
  if not a.video:ap.error('--video required')
  from native_input import decode,process
  from native_memory import encode
  d=decode(pathlib.Path(a.video).resolve())
  if not 7<=d['video_duration']<=23:ap.error('This preview is validated only on clips of 7–23 seconds. Trim an actual clip locally first.')
  if (cache/'manifest.json').exists() and json.load(open(cache/'manifest.json'))['source_sha256']!=d['source_sha256']:ap.error('Choose a new cache folder for a different clip.')
  m,p=load_model();x=process(p,d,'Analyze the recorded audiovisual observation.','combined');s,enc=encode(m,x);mem,loc=pool_native(s,x)
  np.savez_compressed(cache/'memory.npz',memory=mem,location=loc)
  arrays={k+'_bf16_bits':v.to(torch.bfloat16).view(torch.uint16).numpy() for k,v in s.items()}
  arrays.update({k:x[k].numpy() for k in ('video_grid_thw','video_second_per_grid','feature_attention_mask')})
  np.savez_compressed(cache/'native.npz',**arrays)
  meta=dict(source_sha256=d['source_sha256'],duration=d['video_duration'],decoded_frames=d['native_decoded_frames'],sampled_frames=d['actual_sample_count'],actual_pts=d['times'],audio_samples=d['audio_samples'],video_tokens=len(s['video']),audio_tokens=len(s['audio']),memory_tokens=len(mem),encoder_s=enc,files={n:digest(cache/n) for n in ('memory.npz','native.npz')})
  (cache/'manifest.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2));return
 meta=json.load(open(cache/'manifest.json'));z=np.load(verify(cache,'memory.npz',meta))
 if a.command=='search':
  if not a.event:ap.error('--event required')
  print(json.dumps(find(z['memory'],z['location'],meta['duration'],a.event,ROOT),indent=2));return
 if not a.question or not a.choices:ap.error('--question and three --choices required')
 from native_memory import tokens,formatq,prepare_emb,logits
 m,p=load_model();q=question_features(m,p,a.question,a.choices);pre=np.load(ROOT/'learned/train_only_pca.npz');loc=z['location'];x=project(z['memory'],pre,'memory');qq=project(q[0],pre,'text')[None];tm=np.clip(loc[:,1]/meta['duration'],0,1)
 feat=np.stack([loc[:,0]==0,loc[:,0]==1,tm,np.sin(np.pi*tm),np.cos(np.pi*tm),loc[:,2],loc[:,3]],axis=-1).astype(np.float32)
 x=torch.from_numpy(np.concatenate([x,feat],1));qq=torch.from_numpy(qq);hidden=json.load(open(ROOT/'learned/selection.lock.json'))['selected']['attention']['hidden'];label_dim=np.load(ROOT/'joint/ontology_pca.npz')['components'].shape[0];probs=[]
 for seed in (42,43,44):
  jm=JointMemory(qq.shape[-1],hidden,label_dim).eval();w=np.load(ROOT/f'joint/joint-seed{seed}.npz');jm.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files},strict=True);probs.append(torch.softmax(jm(qq,x)[0],dim=-1).numpy())
 joint=np.mean(probs,0);np.savez_compressed(cache/'query-memory.npz',memory=z['memory'],location=loc,text=q,question_ids=np.array([0]))
 txt=query(cache/'query-memory.npz',0,meta['duration'],ROOT/'learned','text')
 nz=np.load(verify(cache,'native.npz',meta));sens={k:torch.from_numpy(nz[k+'_bf16_bits']).view(torch.bfloat16) for k in ('video','audio')};inputs={k:torch.from_numpy(nz[k]) for k in ('video_grid_thw','video_second_per_grid','feature_attention_mask')}
 question=formatq(dict(question=a.question,options=a.choices));start=time.perf_counter();ids=tokens(p,{},'combined',inputs,question);em,pos=prepare_emb(m,ids,inputs,'combined',sens);h=m.model(inputs_embeds=em,position_ids=pos,attention_mask=torch.ones_like(ids),use_cache=False,return_dict=True).last_hidden_state;stock=torch.softmax(logits(m,h,p),dim=-1).numpy()
 def result(p):return dict(choice=a.choices[int(np.argmax(p))],scores=np.asarray(p).tolist())
 print(json.dumps(dict(question=a.question,choices=a.choices,acwa_joint=result(joint),learned_text_control=result(txt['uncalibrated_probability']),omni_native=result(stock),omni_query_s=time.perf_counter()-start,note='Research comparison of uncalibrated choices. No model guarantees correctness; ACWA has not demonstrated a general QA improvement.'),indent=2,ensure_ascii=False))
if __name__=='__main__':main()
