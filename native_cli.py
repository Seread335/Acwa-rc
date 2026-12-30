"""Private ACWA-Sense Omni research entry point. No network during inference."""
import argparse,pathlib,json,time,hashlib,resource,torch,numpy as np
from transformers import Qwen2_5OmniProcessor
import native_memory as nm
from native_input import decode,process
from load_native import load
from stream_memory import StreamPrompt,chunk_views
from acwa_world.state import WorldState
@torch.inference_mode()
def ingest(path,cache,m,p):
 d=decode(path);cache.mkdir(parents=True,exist_ok=True)
 if (cache/'result.json').exists() and json.load(open(cache/'result.json'))['source_sha256']!=d['source_sha256']:raise ValueError('cache already belongs to different recording')
 sf={'video':[],'audio':[]};meta={'video_grid_thw':[],'feature_attention_mask':[],'video_second_per_grid':[]};timeline=[];state=WorldState(d['source_sha256'][:16],horizon_s=1e9)
 for a,b,ii,z in chunk_views(d):
  x=process(p,z,'Describe what is present in the supplied observation.','combined');s,enc=nm.encode(m,x)
  for k in sf:sf[k].append(s[k])
  for k in meta:meta[k].append(x[k])
  state.step(b,[],scene_update={'chunk_end':b,'video_history_count':sum(len(x) for x in sf['video']),'audio_history_count':sum(len(x) for x in sf['audio']),'coordinate_frame':'native video; metric 3D unknown'})
  timeline.append(dict(start_s=a,end_s=b,source_frame_indices=[d['frame_indices'][i] for i in ii],source_pixel_hashes=[d['pixel_sha256'][i] for i in ii],audio_sha256=hashlib.sha256(z['wave'].astype('<f4').tobytes()).hexdigest(),audio_samples=len(z['wave']),video_tokens=len(s['video']),audio_tokens=len(s['audio']),state=state.scene_memory.copy(),encoder_s=enc))
 arr={k:torch.cat(v).float().numpy() for k,v in sf.items()};arr.update({k:torch.cat(v).numpy() for k,v in meta.items()})
 np.savez_compressed(cache/'stream_native_tokens.npz',**arr)
 result={'source_sha256':d['source_sha256'],'source_waveform_sha256':d['waveform_sha256'],'native_frame_count':d['native_decoded_frames'],'chunks':timeline,'actual_sample_count':d['actual_sample_count'],'token_file_sha256':hashlib.sha256((cache/'stream_native_tokens.npz').read_bytes()).hexdigest()}
 (cache/'result.json').write_text(json.dumps(result,indent=2));return result
@torch.inference_mode()
def ask(cache,question,choices,m,p):
 r=json.load(open(cache/'result.json'));f=cache/'stream_native_tokens.npz'
 if r.get('token_file_sha256') and hashlib.sha256(f.read_bytes()).hexdigest()!=r['token_file_sha256']:raise ValueError('cache hash mismatch')
 z=np.load(f)
 sens={k:torch.from_numpy(z[k]).to(torch.bfloat16) for k in ('video','audio')};meta={k:torch.from_numpy(z[k]) for k in ('video_grid_thw','feature_attention_mask','video_second_per_grid')}
 nm.prompt=StreamPrompt([(x['start_s'],x['end_s']) for x in r['chunks']])
 text=question+'\n'+('\n'.join(f'{a}. {v}' for a,v in zip('ABC',choices))+'\nAnswer with only the letter A, B, or C.' if choices else 'Answer briefly based only on the observations. If uncertain, say so.')
 ids=nm.tokens(p,{},'combined',meta,text);emb,pos=nm.prepare_emb(m,ids,meta,'combined',sens)
 at=time.perf_counter();o=m.model(inputs_embeds=emb,position_ids=pos,attention_mask=torch.ones_like(ids),use_cache=True,return_dict=True)
 pref_s=time.perf_counter()-at
 logits=m.lm_head(o.last_hidden_state[:,-1:]).float()[0,0]
 if choices:
  l=nm.logits(m,o.last_hidden_state,p);answer=choices[int(l.argmax())];probs=torch.softmax(l,dim=-1).tolist()
 else:
  seq=[];cache_obj=o.past_key_values;n=ids.shape[-1];base=int(pos.max())+1
  eos=m.config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos]);eos.add(p.tokenizer.convert_tokens_to_ids('<|im_end|>'))
  for it in range(24):
   tok=int(logits.argmax())
   if tok in eos:break
   seq.append(tok)
   e=m.get_input_embeddings()(torch.tensor([[tok]]))
   pp=torch.full((3,1,1),base+it,dtype=torch.long)
   o=m.model(inputs_embeds=e,position_ids=pp,attention_mask=torch.ones((1,n+it+1),dtype=torch.long),cache_position=torch.tensor([n+it]),past_key_values=cache_obj,use_cache=True,return_dict=True);cache_obj=o.past_key_values
   logits=m.lm_head(o.last_hidden_state[:,-1:]).float()[0,0]
  answer=p.tokenizer.decode(seq,skip_special_tokens=True).strip();probs=None
 return dict(question=question,answer=answer,uncalibrated_choice_probability=probs,readout_s=time.perf_counter()-at,prefix_s=pref_s,evidence_available_intervals=[[x['start_s'],x['end_s']] for x in r['chunks']],source_sha256=r['source_sha256'],note='Native AV chunk memory, offline replay; answer not guaranteed correct; evidence intervals are input intervals, not attribution; metric 3D unknown.')
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('command',choices=['ingest','ask']);ap.add_argument('--video');ap.add_argument('--cache',required=True);ap.add_argument('--question');ap.add_argument('--choices',nargs=3)
 a=ap.parse_args();p=Qwen2_5OmniProcessor.from_pretrained('model',local_files_only=True);m=load();cache=pathlib.Path(a.cache)
 if a.command=='ingest':
  if not a.video:ap.error('--video required')
  result=ingest(a.video,cache,m,p)
 else:
  if not a.question:ap.error('--question required')
  result=ask(cache,a.question,a.choices,m,p)
 print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
