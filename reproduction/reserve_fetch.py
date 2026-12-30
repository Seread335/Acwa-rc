import pathlib,json,zipfile,struct,zlib,hashlib,concurrent.futures,time,requests,sys
from remote_zip import Remote
D=pathlib.Path('reserve/data')
scope=json.load(open(D/'scope.json'))
def split_read(split):
 rows=[x for x in scope['rows'] if x['split']==split and x['role']=='reserve']
 url='https://storage.googleapis.com/dm-perception-test/zip_data/'+split+'_videos.zip'
 primary=Remote(url);z=zipfile.ZipFile(primary)
 infos=sorted(z.infolist(),key=lambda x:x.header_offset);offsets={x.filename:(infos[i+1].header_offset if i+1<len(infos) else z.start_dir) for i,x in enumerate(infos)}
 by={pathlib.Path(x.filename).stem:x for x in infos if x.filename.endswith('.mp4')}
 expected=(primary.size,primary.gen,primary.etag);print(split,'publisher',expected,'selected',len(rows),flush=True)
 def fetch_member(row):
  n=row['id'];info=by[n];a=info.header_offset;b=offsets[info.filename]-1
  assert b-a+1>=info.compress_size+30 and b-a+1-info.compress_size<65536
  records=[];first=None
  for reread in range(2):
   for attempt in range(3):
    try:
     r=requests.get(url,params={'generation':primary.gen,'range_key':f'{a}-{b}-acwa215-{reread}'},headers={'Range':f'bytes={a}-{b}','If-Match':primary.etag},timeout=(30,120))
     assert r.status_code==206 and r.headers.get('content-range')==f'bytes {a}-{b}/{primary.size}' and r.headers.get('etag')==primary.etag and r.headers.get('x-goog-generation')==primary.gen
     raw=r.content;assert len(raw)==b-a+1
     assert raw[:4]==b'PK\x03\x04'
     header=struct.unpack('<4s5H3I2H',raw[:30]);namelen,extra=header[-2:]; assert raw[30:30+namelen].decode()==info.filename
     start=30+namelen+extra; comp=raw[start:start+info.compress_size];assert len(comp)==info.compress_size
     if info.compress_type==0: data=comp
     elif info.compress_type==8:data=zlib.decompress(comp,-15)
     else:
      dec=zipfile._get_decompressor(info.compress_type); data=dec.decompress(comp)
      if hasattr(dec,'flush'): data+=dec.flush()
      assert not hasattr(dec,'eof') or dec.eof
     assert len(data)==info.file_size and zlib.crc32(data)&0xffffffff==info.CRC
     h=hashlib.sha256(data).hexdigest()
     if first is None:first=h;(D/(n+'.mp4')).write_bytes(data)
     else:assert h==first
     records.append(dict(reread=reread,range=[a,b],compressed_member_sha256=hashlib.sha256(raw).hexdigest(),mp4_sha256=h))
     break
    except Exception as e:
     print('retry',n,reread,attempt,repr(e),flush=True)
     if attempt==2:raise
     time.sleep(1)
  return dict(**row,name=info.filename,size=info.file_size,crc32=f'{info.CRC:08x}',sha256=first,source=url,generation=primary.gen,etag=primary.etag,publisher_size=primary.size,independent_reads=records)
 # Fetch dev first only on dedicated split, train in fixed round order. Log each as soon verified, enables extraction while downloads continue.
 with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
  for rec in ex.map(fetch_member,rows):
   path=D/(rec['id']+'.verified.json');path.write_text(json.dumps(rec,indent=2));print('VERIFIED',rec['id'],rec['size'],rec['sha256'],flush=True)
if __name__=='__main__':split_read(sys.argv[1])
