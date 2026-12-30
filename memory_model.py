import torch, math
from torch import nn

class MemoryReadout(nn.Module):
 def __init__(self,d,hidden,mode,drop=.15):
  super().__init__();self.mode=mode;self.hidden=hidden
  self.qproj=nn.Sequential(nn.Linear(d,hidden),nn.LayerNorm(hidden),nn.GELU(),nn.Dropout(drop))
  if mode!='text':
   self.kproj=nn.Sequential(nn.Linear(d+7,hidden),nn.LayerNorm(hidden))
   self.vproj=nn.Sequential(nn.Linear(d+7,hidden),nn.LayerNorm(hidden),nn.GELU())
  self.head=nn.Sequential(nn.Linear(hidden if mode=='text' else hidden*3,hidden),nn.GELU(),nn.Dropout(drop),nn.Linear(hidden,1))
 def forward(self,q,x,return_weights=False):
  q=self.qproj(q)
  if self.mode=='text':return self.head(q).squeeze(-1)
  k=self.kproj(x);v=self.vproj(x)
  if self.mode.startswith('attention'):
   scores=torch.einsum('bch,th->bct',q,k)/math.sqrt(self.hidden)
   if self.mode=='attention_video':scores=scores.masked_fill(~x[:,-7].bool(),-torch.inf)
   if self.mode=='attention_audio':scores=scores.masked_fill(~x[:,-6].bool(),-torch.inf)
   w=torch.softmax(scores,dim=-1)
   c=w@v
  elif self.mode=='mean':
   c=v.mean(0).expand_as(q);w=None
  elif self.mode=='last':
   c=v[-min(5,len(v)):].mean(0).expand_as(q);w=None
  z=self.head(torch.cat([q,c,q*c],dim=-1)).squeeze(-1)
  return (z,w) if return_weights else z
