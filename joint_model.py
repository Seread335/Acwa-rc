import math,torch
from torch import nn
from memory_model import MemoryReadout
class JointMemory(MemoryReadout):
 def __init__(self,dim,hidden,label_dim):
  super().__init__(dim,hidden,'attention')
  self.eq=nn.Sequential(nn.Linear(label_dim,self.hidden),nn.LayerNorm(self.hidden),nn.GELU(),nn.Dropout(.15))
  self.gate=nn.Linear(label_dim,2)
 def event(self,r):
  k=self.kproj(r['x']);q=self.eq(r['ev']);score=(q@k.T)/math.sqrt(self.hidden)
  b=torch.einsum('lt,mbt->lmb',score,r['A']);valid=(r['A'].sum(-1)>0).float()
  g=torch.softmax(self.gate(r['ev']),dim=-1);w=g[:,:,None]*valid[None,:,:];w=w/w.sum(1,keepdim=True).clamp_min(1e-6)
  return (b*w).sum(1),g
