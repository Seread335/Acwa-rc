import os,time,json,resource,pathlib,torch
from transformers import Qwen2_5OmniForConditionalGeneration,Qwen2_5OmniConfig,PreTrainedModel,BitsAndBytesConfig,Qwen2_5OmniProcessor
from bitsandbytes.nn import Linear4bit
torch.set_num_threads(5);torch.set_num_interop_threads(1)
def load():
 st=time.perf_counter();cfg=Qwen2_5OmniConfig.from_pretrained('thinker_model',local_files_only=True);assert not cfg.enable_audio_output
 b=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=False,llm_int8_skip_modules=['thinker.visual','thinker.audio_tower','thinker.lm_head'])
 # Base loader avoids loading irrelevant speaker embeddings; original model class, thinker-only config.
 m,info=PreTrainedModel.from_pretrained.__func__(Qwen2_5OmniForConditionalGeneration,'thinker_model',config=cfg,local_files_only=True,torch_dtype=torch.bfloat16,device_map={'':'cpu'},quantization_config=b,attn_implementation='sdpa',low_cpu_mem_usage=True,output_loading_info=True)
 m.eval();print('load info',info,flush=True)
 assert not info['missing_keys'] and not [k for k in info['unexpected_keys'] if not k.startswith(('talker.','token2wav.'))] and not info['mismatched_keys']
 assert not m.has_talker
 q=[(n,x) for n,x in m.named_modules() if isinstance(x,Linear4bit)]
 assert q and not any(n.startswith(('thinker.visual','thinker.audio_tower','thinker.lm_head')) for n,x in q)
 report=dict(load_s=time.perf_counter()-st,physical_tensor_elements=sum(x.numel() for x in m.parameters()),physical_parameter_bytes=sum(x.numel()*x.element_size() for x in m.parameters()),linear_4bit=len(q),quantized_original_linear_params=sum(x.in_features*x.out_features for n,x in q),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,original_thinker_params=4703464448,missing_keys=info['missing_keys'],unexpected_keys=info['unexpected_keys'],device=str(next(m.parameters()).device),skip_modules=b.llm_int8_skip_modules)
 pathlib.Path('model-load.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
 return m.thinker
if __name__=='__main__':load()
