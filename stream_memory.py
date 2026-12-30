"""Causal offline replay: native AV chunks in actual WorldState, no future chunk embeddings."""
import json,time,pathlib,resource,sys,numpy as np,torch
import native_memory as nm
from native_input import decode,process,FPS,MAX_PIXELS
from load_native import load
from transformers import Qwen2_5OmniProcessor
from acwa_world.state import WorldState
CHUNK_S=4.0
def chunk_views(d):
 t=np.array(d['times']);dur=min(d['video_duration'],len(d['wave'])/16000)
 for start in np.arange(0,dur,CHUNK_S):
  end=min(float(start+CHUNK_S),dur)
  ii=np.flatnonzero((t>=start)&(t<end+1e-9 if end==dur else t<end));a=int(round(start*16000));b=min(len(d['wave']),int(round(end*16000)))
  if not len(ii) or b<=a:raise ValueError('actual chunk missing one modality')
  z=d.copy();z['frames']=d['frames'][ii];z['wave']=d['wave'][a:b]
  yield float(start),float(end),ii,z
class StreamPrompt:
 def __init__(self,bounds):self.bounds=bounds
 def __call__(self,proc,q,mode):
  content=[]
  for a,b in self.bounds:
   content.extend([{'type':'text','text':f'\nObserved interval {a:.2f} to {b:.2f} seconds. '},{'type':'video','video':'actual_video_chunk'}])
  content.append({'type':'text','text':'\n'+q})
  return proc.apply_chat_template([{'role':'system','content':[{'type':'text','text':'You are a helpful assistant. Answer using the supplied real sensory input.'}]},{'role':'user','content':content}],add_generation_prompt=True,tokenize=False)
@torch.inference_mode()
def run(id,m,p,questions,audit=False):
 st=time.perf_counter();d=decode('data/'+id+'.mp4');w=WorldState(id,horizon_s=1e9);sf={'video':[],'audio':[]};meta={'video_grid_thw':[],'feature_attention_mask':[],'video_second_per_grid':[]};q=nm.formatq(questions[0]);timeline=[];bounds=[];ch_frames=[];ch_audio=[]
 for a,b,ii,z in chunk_views(d):
  tic=time.perf_counter()
  x=process(p,z,q,'combined');s,enc=nm.encode(m,x)
  for k in sf:sf[k].append(s[k])
  for k in meta:meta[k].append(x[k])
  # Only the current actual chunk tokens reach WorldState update.
  w.step(b,[],scene_update=dict(current_chunk=len(bounds),video_history_count=sum(len(x) for x in sf['video']),audio_history_count=sum(len(x) for x in sf['audio']),coordinate_frame='native video; metric 3D unknown'))
  timeline.append(dict(start_s=a,end_s=b,source_frame_indices=[d['frame_indices'][i] for i in ii],source_pixel_hashes=[d['pixel_sha256'][i] for i in ii],audio_sha256=nm.hashlib.sha256(z['wave'].astype('<f4').tobytes()).hexdigest(),audio_samples=len(z['wave']),video_tokens=len(s['video']),audio_tokens=len(s['audio']),encoder_s=enc,chunk_total_s=time.perf_counter()-tic,state=w.scene_memory.copy()))
  bounds.append((a,b));ch_frames.append(z['frames']);ch_audio.append(z['wave'])
  print('CHUNK',id,a,b,len(s['video']),len(s['audio']),round(enc,2),flush=True)
 sens={k:torch.cat(v) for k,v in sf.items()};meta={k:torch.cat(v) for k,v in meta.items()}
 nm.prompt=StreamPrompt(bounds)
 meta['input_ids']=nm.tokens(p,d,'combined',meta,q)
 # Independent official multi-video processor token layout check on same actual frames + audio.
 if audit:
  inp=p(text=[nm.prompt(p,q,'combined')],videos=ch_frames,audio=ch_audio,return_tensors='pt',padding=True,videos_kwargs={'size':{'shortest_edge':4*28*28,'longest_edge':MAX_PIXELS},'do_sample_frames':False,'fps':FPS,'use_audio_in_video':True})
  assert torch.equal(inp['input_ids'],meta['input_ids'])
  assert torch.equal(inp['video_grid_thw'],meta['video_grid_thw'])
  assert torch.equal(inp['feature_attention_mask'],meta['feature_attention_mask'])
 result=nm.eval_mode(m,p,d,questions,'combined',sens,meta,do_audit=False)
 out=pathlib.Path('stream_out')/id;out.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(out/'stream_native_tokens.npz',video=sens['video'].float().numpy(),audio=sens['audio'].float().numpy(),video_grid_thw=meta['video_grid_thw'].numpy(),feature_attention_mask=meta['feature_attention_mask'].numpy(),video_second_per_grid=meta['video_second_per_grid'].numpy())
 payload=dict(name=id,source_sha256=d['source_sha256'],native_frame_count=d['native_decoded_frames'],actual_sample_count=d['actual_sample_count'],source_waveform_sha256=d['waveform_sha256'],chunks=timeline,mode=result,total_s=time.perf_counter()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 (out/'result.json').write_text(json.dumps(payload,indent=2));print('STREAM DONE',id,payload['total_s'],flush=True)
if __name__=='__main__':
 p=Qwen2_5OmniProcessor.from_pretrained('model',local_files_only=True);q=json.load(open('data/questions.json'));m=load()
 for id in sys.argv[1:]:run(id,m,p,q[id]['questions'],audit=id=='video_9253')
