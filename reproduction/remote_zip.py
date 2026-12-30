import io,requests,zipfile,json,pathlib,hashlib,time,sys
class Remote(io.RawIOBase):
 def __init__(self,url):
  self.url=url;self.s=requests.Session();r=self.s.head(url,timeout=60);r.raise_for_status()
  self.size=int(r.headers['x-goog-stored-content-length']); self.gen=r.headers['x-goog-generation'];self.etag=r.headers['etag'];self.pos=0;self.log=[]
 def seekable(self):return True
 def readable(self):return True
 def tell(self):return self.pos
 def seek(self,off,whence=0):
  self.pos=off if whence==0 else self.pos+off if whence==1 else self.size+off
  return self.pos
 def read(self,n=-1):
  if n<0:n=self.size-self.pos
  n=min(n,self.size-self.pos)
  if n<=0:return b''
  a=self.pos;b=a+n-1
  for i in range(3):
   try:
    # Include a unique range-specific query to avoid a stale intermediary cache response.
    r=self.s.get(self.url,params={'generation':self.gen,'range_key':f'{a}-{b}'},headers={'Range':f'bytes={a}-{b}','If-Match':self.etag},timeout=(30,150))
    assert r.status_code==206,(r.status_code,r.text[:100] if r.status_code>=400 else 'nonrange')
    assert r.headers['content-range']==f'bytes {a}-{b}/{self.size}',r.headers.get('content-range')
    assert r.headers.get('etag')==self.etag and r.headers.get('x-goog-generation')==self.gen
    assert len(r.content)==n
    self.pos+=n;self.log.append([a,b,n,hashlib.sha256(r.content).hexdigest()]);return r.content
   except Exception as e:
    print('retry',a,b,repr(e),flush=True)
    if i==2:raise
    time.sleep(1)
def main(split,ids):
 url='https://storage.googleapis.com/dm-perception-test/zip_data/'+split+'_videos.zip'
 f=Remote(url);z=zipfile.ZipFile(f);selected={}
 for id in ids:
  names=[n for n in z.namelist() if pathlib.Path(n).name==id+'.mp4'];assert len(names)==1,(id,names)
  names=names[0];info=z.getinfo(names);b=z.read(names)
  path=pathlib.Path('data')/(id+'.mp4');path.write_bytes(b)
  selected[id]=dict(name=names,crc32=f'{info.CRC:08x}',size=info.file_size,sha256=hashlib.sha256(b).hexdigest())
  print(split,id,selected[id],flush=True)
 # independent second actual range reads, no reuse.
 f2=Remote(url);assert f2.gen==f.gen and f2.etag==f.etag
 z2=zipfile.ZipFile(f2)
 for id,v in selected.items():
  b=z2.read(v['name']);assert hashlib.sha256(b).hexdigest()==v['sha256'] and len(b)==v['size'];print('independent reread verified',id,flush=True)
 pathlib.Path('data',split+'-video-manifest.json').write_text(json.dumps(dict(source=url,publisher_size=f.size,generation=f.gen,etag=f.etag,selected=selected,first_ranges=f.log,second_ranges=f2.log),indent=2))
if __name__=='__main__':
 scope=json.load(open('data/scope.json'));main('sample',scope['pilot']) if sys.argv[1]=='sample' else main('valid',[x[1] for x in scope['development_validation']])
