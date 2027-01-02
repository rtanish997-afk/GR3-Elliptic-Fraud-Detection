from common import *
import torch as tr
from scipy.sparse import csr_matrix
from torch import nn
tr.set_num_threads(3)
i,j=d['edge_index']
assert (t[i]==t[j]).all()
n=len(y)
A=csr_matrix((np.ones(len(i)*2+n,np.float32),(np.r_[i,j,np.arange(n)],np.r_[j,i,np.arange(n)])),shape=(n,n))
deg=np.asarray(A.sum(1)).flatten()**-.5
A=A.multiply(deg[:,None]).multiply(deg).tocsr()
def prepare(m,h):
 ref=X[t<=t[m].max()]
 z=A@np.clip((X-ref.mean(0))/np.maximum(ref.std(0),1e-6),-8,8)
 def subset(mask):
  sub=A[mask]
  idx,inv=np.unique(sub.indices,return_inverse=True)
  adj=tr.sparse_csr_tensor(sub.indptr,inv,sub.data,size=(mask.sum(),len(idx)))
  return tr.tensor(z[idx],dtype=tr.float32),adj
 return subset(m),subset(h),tr.tensor(y[m],dtype=tr.float32),tr.tensor(weights(X,m),dtype=tr.float32)
def run(data,s,cfg,adapt):
 tr.manual_seed(s)
 train,test,target,w=data
 units,lr,pos,epochs=cfg
 model=nn.Sequential(nn.Linear(43,units),nn.ReLU(),nn.Linear(units,1,bias=False))
 opt=tr.optim.Adam(model.parameters(),lr=lr,weight_decay=.0001)
 def forward(z,adj):return (adj@model(z)).flatten()
 for ep in range(epochs):
  opt.zero_grad()
  loss=nn.functional.binary_cross_entropy_with_logits(forward(*train),target,weight=w if adapt else None,pos_weight=tr.tensor(float(pos)))
  loss.backward();opt.step()
 with tr.no_grad():return forward(*test).sigmoid().numpy()
dev=prepare(a,v)
final=prepare(b,q)
grid=[(16,.015,4,30),(32,.01,8,60),(64,.005,2,80),(32,.02,1,60)]
rows=[]
for s in seeds:
 for adapt in [False,True]:
  name='GCNweighted' if adapt else 'GCNtuned'
  best=-1
  for cfg in grid:
   c,f=threshold(run(dev,s,cfg,adapt))
   rows.append((s,name,*cfg,c,f))
   if f>best:best,chosen,th=f,cfg,c
  save(name,s,run(final,s,chosen,adapt),th)
  pd.DataFrame(rows,columns='seed model hidden lr pos epochs cutoff valF1'.split()).to_csv(R/'grid.csv',index=False)
  print(s,name,chosen,best,flush=True)
