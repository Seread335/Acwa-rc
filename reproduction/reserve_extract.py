import pathlib,json,time
import extract_data as e
import stock_dev as s
R=e.ROOT/'reserve';e.D=s.D=R/'data';e.O=s.O=R/'tokens';s.T=R/'stock'
q=json.load(open(e.D/'questions.json'));rows=json.load(open(e.D/'scope.json'))['rows']
for n,h in {'model-00001-of-00003.safetensors':'349972cebff443030e9e96e1e930d7230979c6961cf046fa29fc580e4bcf49a6','model-00002-of-00003.safetensors':'b29a76dfefb3aa33a5bd0faa19c681d039a44de57223653ea0e933df728c6d8c'}.items():assert e.sha_file(e.OMNI/'model'/n)==h
p=e.Qwen2_5OmniProcessor.from_pretrained('model',local_files_only=True);m=e.load()
for i,row in enumerate(rows):
 for j in range(180):
  if e.go(row,m,p,q):break
  time.sleep(2)
 else:raise RuntimeError(row['id'])
 n=row['id'];assert (e.O/n/'manifest.json').exists()
 s.run(n,m,p,q[n]['questions'],audit=i==0)
