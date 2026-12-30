"""ACWA-Sense research: store actual Qwen Omni projected video/audio features; native time-aligned token readout."""
import sys,json,time,resource,pathlib,hashlib,math,os
import numpy as np,torch
from transformers import Qwen2_5OmniProcessor
from native_input import decode,process,prompt,FPS,MAX_PIXELS
from load_native import load
sys.path.insert(0,str(pathlib.Path('ACWA-Sense/release').resolve()))
from acwa_world.state import WorldState
def formatq(x):
 return x['question']+'\n'+'\n'.join(f'{a}. {b}' for a,b in zip('ABC',x['options']))+'\nAnswer with only the letter A, B, or C.'
def tokens(proc,d,mode,inputs,q):
 if q is None:return inputs['input_ids']
 text=[prompt(proc,q,mode)]
 if mode!='question':
  mask=inputs.get('feature_attention_mask')
  audios=iter(((mask.sum(-1)-1)//2-1)//2+1) if mask is not None else iter([])
  # formula identical to current pinned official processor
  if mask is not None:
   input_lengths=(mask.sum(-1)-1)//2+1; audios=iter(((input_lengths-2)//2+1).tolist())
  text=proc.replace_multimodal_special_tokens(text,audios,iter(inputs.get('image_grid_thw',[])),iter(inputs.get('video_grid_thw',[])),iter(inputs['video_second_per_grid'].tolist() if 'video_second_per_grid' in inputs else []),use_audio_in_video=mode=='combined',position_id_per_seconds=25,seconds_per_chunk=2.0)
 return proc.tokenizer(text,return_tensors='pt',padding=True).input_ids
def prepare_emb(m,ids,inputs,mode,sensory):
 em=m.get_input_embeddings()(ids)
 for name,token in [('video',m.config.video_token_index),('audio',m.config.audio_token_index)]:
  if name not in sensory or (mode not in ['combined',name]):continue
  h=sensory[name].to(em.dtype);mask=(ids==token)
  assert int(mask.sum())==h.shape[0],(name,int(mask.sum()),h.shape)
  em[mask]=h
 mask=torch.ones_like(ids)
 lens=inputs['feature_attention_mask'].sum(-1) if 'feature_attention_mask' in inputs else None
 pos,delta=m.get_rope_index(ids,inputs.get('image_grid_thw'),inputs.get('video_grid_thw'),mask,mode=='combined',lens,inputs.get('video_second_per_grid'))
 return em,pos
def logits(m,h,proc):
 a=m.lm_head(h[:,-1:]).float()[0,0]
 choices=[proc.tokenizer.encode(c,add_special_tokens=False) for c in 'ABC']; assert all(len(x)==1 for x in choices)
 scores=a[[x[0] for x in choices]];return scores
def lcp(seq):
 n=min(len(x[0]) for x in seq); vals=torch.stack([x[0,:n] for x in seq]);diff=torch.where((vals!=vals[0:1]).any(0))[0];return int(diff[0]) if len(diff) else n-1
@torch.inference_mode()
def eval_mode(m,proc,d,questions,mode,sensory,inputs,do_audit=False):
 st=time.perf_counter()
 iids=[tokens(proc,d,mode,inputs,formatq(q)) for q in questions]
 # Pinned official processor identical token expansion on actual first query.
 assert torch.equal(iids[0],inputs['input_ids']),(mode,iids[0].shape,inputs['input_ids'].shape)
 n=lcp(iids);assert n>0
 em0,pos0=prepare_emb(m,iids[0],inputs,mode,sensory)
 prefix=em0[:,:n];posp=pos0[:,:,:n]
 cache=m.model(inputs_embeds=prefix,position_ids=posp,attention_mask=torch.ones((1,n),dtype=torch.long),use_cache=True,return_dict=True).past_key_values
 assert cache.get_seq_length()==n
 prefix_s=time.perf_counter()-st
 ans=[]
 for it,(q,ids) in enumerate(zip(questions,iids)):
  em,pos=prepare_emb(m,ids,inputs,mode,sensory)
  assert torch.equal(pos[:,:,:n],posp) and torch.equal(em[:,:n],prefix)
  t=time.perf_counter()
  h=m.model(inputs_embeds=em[:,n:],position_ids=pos[:,:,n:],attention_mask=torch.ones_like(ids),cache_position=torch.arange(n,ids.shape[-1]),past_key_values=cache,use_cache=True,return_dict=True)
  cache=h.past_key_values
  assert cache.get_seq_length()==ids.shape[-1]
  l=logits(m,h.last_hidden_state,proc);s=time.perf_counter()-t
  cache.crop(n);assert cache.get_seq_length()==n
  if it==0 and do_audit:
   # Real stock native features on the same real clip, no cache. Compare last-token logits after exact injection.
   full=m.model(inputs_embeds=em,position_ids=pos,attention_mask=torch.ones_like(ids),use_cache=False,return_dict=True)
   l2=logits(m,full.last_hidden_state,proc)
   diff=float((l-l2).abs().max());print('CACHE AUDIT',mode,'logit max delta',diff,'choices',int(l.argmax()),int(l2.argmax()),flush=True)
   pathlib.Path('cache-audit-'+mode+'.json').write_text(json.dumps(dict(logit_max_abs_diff=diff,cached_logits=l.tolist(),full_logits=l2.tolist(),same_argmax=bool(l.argmax()==l2.argmax()),source_sha256=d['source_sha256'])))
  ans.append(dict(id=q['id'],option=int(l.argmax()),answer=q['options'][int(l.argmax())],logits=l.tolist(),probability=torch.softmax(l,dim=-1).tolist(),query_s=s,input_tokens=ids.shape[-1]))
  print(mode,q['id'],ans[-1]['option'],round(s,3),flush=True)
 return dict(mode=mode,prefix_tokens=n,prefix_s=prefix_s,answers=ans,total_s=time.perf_counter()-st)
@torch.inference_mode()
def encode(m,inputs):
 st=time.perf_counter();sens={}
 if 'pixel_values_videos' in inputs:
  sens['video']=m.get_video_features(inputs['pixel_values_videos'],inputs['video_grid_thw']).detach().cpu()
 if 'input_features' in inputs:
  sens['audio']=m.get_audio_features(inputs['input_features'].to(torch.bfloat16),inputs['feature_attention_mask']).detach().cpu()
 return sens,time.perf_counter()-st
def run(id,m,p,qset,modes):
 st=time.perf_counter();d=decode('data/'+id+'.mp4');questions=qset[id]['questions'];out=pathlib.Path('out')/id;out.mkdir(parents=True,exist_ok=True)
 combined=process(p,d,formatq(questions[0]),'combined')
 sens,enc=encode(m,combined);print('ENCODE',id,[(k,tuple(v.shape)) for k,v in sens.items()],enc,flush=True)
 # Model's native combined tensors reused for modes only if preprocessing exactly identical.
 arrays={k:v.float().numpy() for k,v in sens.items()}
 arrays.update(video_grid_thw=combined['video_grid_thw'].numpy(),audio_mask=combined['feature_attention_mask'].numpy(),video_second_per_grid=combined['video_second_per_grid'].numpy(),frame_pts=np.array(d['times']))
 np.savez_compressed(out/'native_tokens.npz',**arrays)
 state=WorldState(id,horizon_s=1e9)
 metadata={k:v for k,v in d.items() if k not in ('wave','frames')}
 # Actual native video and audio token counts are stored separately in a common recording state;
 # video encoder sees whole sampled video, therefore not claiming causal prefix encodings.
 state.step(float(d['video_duration']),[],scene_update={'source':d['source_sha256'],'video_token_count':len(sens['video']),'audio_token_count':len(sens['audio']),'coordinate_frame':'native video, metric 3D unknown'})
 results={}
 for mode in modes:
  x=combined if mode=='combined' else process(p,d,formatq(questions[0]),mode)
  if mode=='video':assert torch.equal(x['pixel_values_videos'],combined['pixel_values_videos']) and torch.equal(x['video_grid_thw'],combined['video_grid_thw'])
  if mode=='audio':assert torch.equal(x['input_features'],combined['input_features']) and torch.equal(x['feature_attention_mask'],combined['feature_attention_mask'])
  results[mode]=eval_mode(m,p,d,questions,mode,sens,x,do_audit=(id=='video_9253' and mode=='combined'))
 result=dict(**metadata,video_token_count=len(sens['video']),audio_token_count=len(sens['audio']),visual_embedding_dim=sens['video'].shape[-1],audio_embedding_dim=sens['audio'].shape[-1],encoder_s=enc,world_state=state.scene_memory,modes=results,total_s=time.perf_counter()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 (out/'result.json').write_text(json.dumps(result,indent=2));print('DONE',id,result['total_s'],flush=True)
if __name__=='__main__':
 q=json.load(open('data/questions.json'));p=Qwen2_5OmniProcessor.from_pretrained('model',local_files_only=True);m=load()
 for id in sys.argv[1:]:run(id,m,p,q,['combined','video','audio','question'])
