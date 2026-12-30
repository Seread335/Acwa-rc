import pathlib,json,os,hashlib
src=pathlib.Path('model').resolve();p=pathlib.Path('thinker_model');p.mkdir(exist_ok=True)
idx=json.load(open(src/'model.safetensors.index.json'));wm={k:v for k,v in idx['weight_map'].items() if k.startswith('thinker.')}
assert len(wm)==1442 and set(wm.values())=={'model-00001-of-00003.safetensors','model-00002-of-00003.safetensors'}
idx['weight_map']=wm;idx['metadata']['total_size']=9406928896
(p/'model.safetensors.index.json').write_text(json.dumps(idx,indent=2))
cfg=json.load(open(src/'config.json'));cfg.update(enable_audio_output=False,enable_talker=False)
(p/'config.json').write_text(json.dumps(cfg,indent=2))
for f in src.iterdir():
 if f.name in ('config.json','model.safetensors.index.json') or not f.is_file():continue
 dest=p/f.name
 if not dest.exists():dest.symlink_to(f)
print('derived index: 1442 actual original thinker tensors; no speech generation weights requested; original shards remain unmodified')
