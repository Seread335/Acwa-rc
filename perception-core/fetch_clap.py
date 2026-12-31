"""Download the official pinned CLAP2-XXS model; no data upload."""
import pathlib,json,hashlib,subprocess,concurrent.futures
D=pathlib.Path(__file__).resolve().parent/'models';d=json.load(open(D/'xxs-source.json'))
assert d['sha']=='2557ac6ae340055f69cf6c2213899a123817d776' and d['cardData']['license']=='apache-2.0'
def get(f):
 n=f['rfilename'];p=D/'xxs'/n;p.parent.mkdir(parents=True,exist_ok=True)
 u=f"https://huggingface.co/laion/clap2-xxs-audioxl-s1B/resolve/{d['sha']}/{n}"
 if not p.exists() or p.stat().st_size!=f['size']:subprocess.run(['curl','-fLsS','--retry','2','-o',str(p),u],check=True)
 assert p.stat().st_size==f['size']
 with p.open('rb') as q:h=hashlib.file_digest(q,'sha256').hexdigest()
 if 'lfs' in f:assert h==f['lfs']['sha256']
 else:assert hashlib.sha1(b'blob '+str(f['size']).encode()+bytes([0])+p.read_bytes()).hexdigest()==f['blobId']
 return dict(file=n,sha256=h,size=f['size'],revision=d['sha'])
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
 r=list(ex.map(get,[f for f in d['siblings'] if f['rfilename'].startswith('open_clip_') or f['rfilename'] in ('README.md','tokenizer.json','tokenizer_config.json')]))
(D/'verified.json').write_text(json.dumps(r,indent=2));print('Verified',len(r),'official model files.')
