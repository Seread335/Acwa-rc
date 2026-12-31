import pathlib,json,hashlib,subprocess,concurrent.futures
P=pathlib.Path(__file__).parent;S=json.load(open(P/'text-model-source.json'));assert S['sha']=='12fd25f77366fa6b3b4b768ec3050bf629380bac' and S['cardData']['license']=='apache-2.0'
D=P/'text_model';D.mkdir(exist_ok=True)
files=['README.md','config.json','generation_config.json','merges.txt','model.safetensors','special_tokens_map.json','tokenizer.json','tokenizer_config.json','vocab.json']
def get(f):
 n=f['rfilename'];dst=D/n;url=f"https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/{S['sha']}/{n}"
 if not dst.exists() or dst.stat().st_size!=f['size']:subprocess.run(['curl','-fsSL','--retry','2','--max-time','600','-o',str(dst),url],check=True)
 b=dst.read_bytes();assert len(b)==f['size'];h=hashlib.sha256(b).hexdigest()
 assert h==f['lfs']['sha256'] if f.get('lfs') else hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==f['blobId']
 return dict(name=n,size=len(b),sha256=h)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:res=list(pool.map(get,[x for x in S['siblings'] if x['rfilename'] in files]))
(P/'text-model-receipts.json').write_text(json.dumps(res,indent=2));print(res,flush=True)
