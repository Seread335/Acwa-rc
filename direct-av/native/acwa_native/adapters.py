"""Explicit native adapter metadata; do not pool the original arrays or align unlike embeddings."""
import pathlib,json
import numpy as np
from .store import NativeTokenStore
def _pairs(pts,groups,per):
    pts=np.asarray(pts,dtype=float)
    if len(pts) not in (groups*2,groups*2-1):raise ValueError('unexpected temporal patch grouping')
    if len(pts)%2:pts=np.r_[pts,pts[-1]]
    return np.repeat(pts.reshape(groups,2),per,axis=0)
def register_known(index,path,*,context_end_s,copy=False):
    path=pathlib.Path(path);m=json.loads((path/'manifest.json').read_text());meta=m['metadata'];enc=meta['encoder_id'];a,_,_=NativeTokenStore(path).load(meta['source_sha256'],enc);keys=[]
    def reg(mod,key,dtype,sp,axes=1,avail=None,mapping='source PTS support; contextual embedding may see whole clip'):
        keys.append(index.register(path,modality=mod,tensor_key=key,native_dtype=dtype,spans=sp,available_after_s=context_end_s,flatten_axes=axes,time_mapping=mapping,per_row_available_after=avail,copy=copy))
    if enc.startswith('Qwen2.5-Omni'):
        if 'video_time_span_s' in a:reg('video','video_bits','bfloat16',a['video_time_span_s'],mapping='native adapter approximate video support; whole-clip attention')
        if 'audio_time_span_s' in a:reg('audio','audio_bits','bfloat16',a['audio_time_span_s'],mapping='native adapter approximate audio support; whole-clip attention')
        if not keys:raise ValueError('Omni observation needs explicit time spans; exact bundle alone is not temporal index')
    elif enc.startswith('CLAP2-XXS'):
        sp=a['audio_time_span_s'];reg('audio','audio_native','float32',sp,avail=sp[:,1],mapping='independently encoded waveform window; exact source sample bounds retained')
    elif enc.startswith('Qwen3-VL'):
        t,h,w=map(int,a['video_grid_thw'][0]);sp=_pairs(a['source_frame_pts_s'],t,(h*w)//4)
        for k in ['video_bits']+sorted(x for x in a if x.startswith('deepstack_') and x.endswith('_bits')):reg('video',k,'bfloat16',sp)
    elif enc.startswith('V-JEPA2.1'):
        pts=a['source_frame_pts_s'];t,h,w=meta.get('video_grid_thw',[len(pts)//2,24,24]);sp=_pairs(pts,t,h*w)
        reg('video','video_tokens',str(a['video_tokens'].dtype),sp)
        e=a['image_endpoint_tokens'];sp0=np.repeat(np.asarray([[pts[0],pts[0]],[pts[-1],pts[-1]]]),e.shape[1],axis=0)
        # independently encoded actual source images; use conservative context end for this batch unless caller registers separately.
        reg('image','image_endpoint_tokens',str(e.dtype),sp0,axes=2,mapping='actual endpoint PTS, batch availability conservative')
    else:raise ValueError('unknown adapter; supply explicit native array and timestamp map via register')
    return keys

def replay_qwen3(model,arrays,choice_token_ids):
    """Model-specific exact replay of final + every DeepStack native tensor.
    Requires the original model revision and native precision, verified by caller.
    """
    import torch
    with torch.inference_mode():
        ids=torch.from_numpy(np.array(arrays['native_ids'],copy=True));em=model.get_input_embeddings()(ids)
        v=torch.from_numpy(np.array(arrays['video_bits'],copy=True)).view(torch.bfloat16)
        mask=ids==model.config.video_token_id
        assert int(mask.sum())==len(v)
        em=em.masked_scatter(mask.unsqueeze(-1).expand_as(em),v.to(em.dtype))
        deep=[torch.from_numpy(np.array(arrays[k],copy=True)).view(torch.bfloat16) for k in sorted(x for x in arrays if x.startswith('deepstack_') and x.endswith('_bits'))]
        assert len(deep)==len(model.config.vision_config.deepstack_visual_indexes)
        o=model.model.language_model(input_ids=None,inputs_embeds=em,position_ids=torch.from_numpy(np.array(arrays['native_rope'],copy=True)),attention_mask=torch.from_numpy(np.array(arrays['native_attention'],copy=True)),visual_pos_masks=mask,deepstack_visual_embeds=deep,use_cache=False,return_dict=True)
        return model.lm_head(o.last_hidden_state[:,-1:])[0,-1,choice_token_ids].float().cpu().numpy()
