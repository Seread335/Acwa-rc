"""Download only official pinned pretrained XCLIP files; verify exact publisher hashes."""
import pathlib,json,hashlib,subprocess,concurrent.futures
P=pathlib.Path(__file__).resolve().parent/'models';d=json.load(open(P/'xclip-source.json'))
assert d['id']=='microsoft/xclip-base-patch32' and d['sha']=='a2e27a78a2b5d802e894b8a1ef14f3a8ce490963' and d['cardData']['license']=='mit'
def fetch(f):
    n=f['rfilename'];p=P/'xclip'/n;p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists() or p.stat().st_size!=f['size']:
        subprocess.run(['curl','-fLsS','--retry','2','-o',str(p),f"https://huggingface.co/{d['id']}/resolve/{d['sha']}/{n}"],check=True)
    assert p.stat().st_size==f['size']
    h=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
    if f.get('lfs'):assert h==f['lfs']['sha256']
    else:assert hashlib.sha1(b'blob '+str(f['size']).encode()+b'\0'+p.read_bytes()).hexdigest()==f['blobId']
    print(n,'verified',f['size'],flush=True)
    return {'file':n,'bytes':f['size'],'sha256':h,'revision':d['sha']}
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as e:
    rows=list(e.map(fetch,[f for f in d['siblings'] if f['rfilename'] not in ('.gitattributes','pytorch_model.bin')]))
(P/'xclip-verified.json').write_text(json.dumps(rows,indent=2))
