import pathlib,sys,os,json,time,torch,numpy as np,hashlib
ROOT=pathlib.Path(__file__).resolve().parent;OMNI=ROOT.parent/'omni_research';sys.path.insert(0,str(OMNI));os.chdir(OMNI)
import native_memory as nm
from native_input import decode,process
from load_native import load
from transformers import Qwen2_5OmniProcessor
D=ROOT/'data';O=ROOT/'tokens';T=ROOT/'stock';T.mkdir(exist_ok=True)
@torch.inference_mode()
def run(n,m,p,questions,audit=False):
 path=O/n;v=json.load(open(path/'manifest.json'));z=np.load(path/'native.npz');assert hashlib.sha256((path/'native.npz').read_bytes()).hexdigest()==v['native_sha256']
 sens={k:torch.from_numpy(z[k+'_bf16_bits']).view(torch.bfloat16) for k in ('video','audio')}
 x={k:torch.from_numpy(z[k]) for k in ('video_grid_thw','video_second_per_grid','feature_attention_mask')}
 x['input_ids']=nm.tokens(p,{},'combined',x,nm.formatq(questions[0]))
 if audit:
  actual=decode(D/(n+'.mp4'));direct=process(p,actual,nm.formatq(questions[0]),'combined')
  for k in ('input_ids','video_grid_thw','video_second_per_grid','feature_attention_mask'):assert torch.equal(x[k],direct[k]),k
  print('native stored-token prompt identical to direct actual processor',n,flush=True)
 qr={'input_ids':nm.tokens(p,{},'question',{},nm.formatq(questions[0]))}
 # No labels read by this inference script.
 r={k:nm.eval_mode(m,p,v,questions,k,sens if k=='combined' else {},u) for k,u in [('combined',x),('question',qr)]}
 (T/(n+'.json')).write_text(json.dumps(r,indent=2));print('STOCK',n,len(questions),sum(x['total_s'] for x in r.values()),flush=True)
if __name__=='__main__':
 q=json.load(open(D/'questions.json'));scope=json.load(open(D/'scope.json'));p=Qwen2_5OmniProcessor.from_pretrained('model',local_files_only=True);m=load()
 dev=[r['id'] for r in scope['rows'] if r['role']=='dev' and (O/r['id']/'manifest.json').exists()]
 for i,n in enumerate(dev):run(n,m,p,q[n]['questions'],audit=i==0)
