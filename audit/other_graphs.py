from common import *
import torch as tr
from torch import nn
from scipy.sparse import csr_matrix
tr.set_num_threads(2)
i,j=d['edge_index'];n=len(t)
assert (t[i]==t[j]).all()
A=csr_matrix((np.ones(len(i),np.float32),(j,i)),shape=(n,n))
S=A.multiply(1/np.maximum(1,A.sum(axis=1).A))
B=A+A.T+csr_matrix((np.ones(n,np.float32),(np.arange(n),np.arange(n))),shape=(n,n))
D=B.sum(axis=1).A**-.5
B=B.multiply(D).multiply(D.T)
def design(m,h):
 ref=X[t<=t[m].max()]
 u=np.clip((X-ref.mean(0))/np.maximum(1e-6,ref.std(0)),-8,8)
 if name=='SAGE':z=np.c_[u,S@u]
 else:
  r=B@u;w=B@r
  z=np.c_[.75*(u+2*r+w),1.5*(u-w),.75*(u-2*r+w)]
 return tr.tensor(z[m]),tr.tensor(z[h]),tr.tensor(y[m],dtype=tr.float32)
def run(data,s,cfg):
 x,h,target=data
 tr.manual_seed(s)
 width,lr,pos,epochs=cfg
 net=nn.Sequential(nn.Linear(x.size(1),width),nn.ReLU(),nn.Linear(width,1))
 opt=tr.optim.Adam(net.parameters(),lr=lr,weight_decay=.0001)
 for epoch in range(epochs):
  opt.zero_grad()
  loss=nn.functional.binary_cross_entropy_with_logits(net(x).flatten(),target,pos_weight=tr.tensor(float(pos)))
  loss.backward();opt.step()
 return net(h).flatten().sigmoid().detach().numpy()
rows=[]
for name in ['SAGE','BetaMLP']:
 dev=design(a,v);final=design(b,q)
 for s in seeds:
  best=-1
  for cfg in [(16,.015,4,30),(32,.01,8,60),(64,.005,2,80),(32,.02,1,60)]:
   c,f=threshold(run(dev,s,cfg))
   rows.append((s,name,*cfg,c,f))
   if f>best:best,chosen,th=f,cfg,c
  save(name,s,run(final,s,chosen),th)
  pd.DataFrame(rows,columns='seed model hidden lr pos epochs cutoff valF1'.split()).to_csv(R/'extra_grid.csv',index=False)
  print(name,s,flush=True)
