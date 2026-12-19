"""Exp43: category hierarchy graph (687 nodes) and message-passing retrieval branch."""
from learn import *
import pandas as pd
from sklearn.model_selection import KFold
save=out/'category43'
torch.set_float32_matmul_precision('high')
def f32(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
doc=f32(np.load(save/'p.npy'));qry=f32(np.load(save/'q.npy'))
offset=np.cumsum([0]+dims)
adj=np.zeros((sum(dims),sum(dims)),np.float32)
for depth in range(1,4):
 for i,node in enumerate(levels[depth]):
  j=levels[depth-1].index(node[:-1])+offset[depth-1]
  adj[j,i+offset[depth]]=adj[i+offset[depth],j]=1
assert adj.sum()==2*(687-13)
A=f32(adj/adj.sum(1,keepdims=True).clip(1))
I=torch.eye(len(A),device='cuda')
class Branch(nn.Module):
 def __init__(self):
  super().__init__()
  self.inst=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,384),nn.GELU(),nn.Linear(384,256))
  self.cat=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,128))
  self.nodes=nn.Parameter(torch.randn(687,128)*.1)
  self.conv=nn.ModuleList([nn.Linear(128,128,bias=False) for _ in range(2)])
  self.adv=nn.Linear(256,500)
 def graph(self,mat):
  h=self.nodes
  for w in self.conv:h=F.normalize(h+w(mat@h),dim=-1)
  return h
 def encode(self,x):
  return F.normalize(self.inst(x),dim=-1),F.normalize(self.cat(x),dim=-1)
