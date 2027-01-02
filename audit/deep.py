from common import *
import torch as T,copy
from torch import nn
from scipy.sparse import csr_matrix,eye
T.set_num_threads(3)
i,j=d['edge_index']; n=len(t)
assert (t[i]==t[j]).all()
A=csr_matrix((np.ones(len(i),np.float32),(j,i)),shape=(n,n))
S=A.multiply(1/np.maximum(1,A.sum(1).A)).tocsr()
B=A+A.T+eye(n,dtype='f')
D=B.sum(1).A**-.5
B=B.multiply(D).multiply(D.T).tocsr()
ref=X[t<=28]
x=np.clip((X-ref.mean(0))/np.maximum(1e-6,ref.std(0)),-6,6)
shift=[k for k in range(35,49) if all(m[k-29].mean()>np.quantile(m[:6].mean(1),.25) for m in [psi,ks])]
def sparse(mat):
 co=mat.tocoo()
 return T.sparse_coo_tensor(T.tensor(np.stack([co.row,co.col]),dtype=T.long),T.tensor(co.data,dtype=T.float32),co.shape).coalesce().to_sparse_csr()
def batch(mask):
 block=G[mask]
 if kind=='BWGNN':
  # Compute the degree-two filters on learned embeddings, only for required nodes.
  idx=np.unique(np.r_[block.indices,np.flatnonzero(mask)])
  mids=G[idx]
  nodes=np.unique(np.r_[idx,mids.indices])
  return T.tensor(z[nodes]),sparse(mids[:,nodes]),sparse(block[:,idx]),np.searchsorted(nodes,np.flatnonzero(mask)),np.searchsorted(nodes,idx)
 nodes=np.unique(np.r_[block.indices,np.flatnonzero(mask)])
 return T.tensor(z[nodes]),sparse(block[:,nodes]),np.searchsorted(nodes,np.flatnonzero(mask))
class Net(nn.Module):
 def __init__(self,h,drop):
  super().__init__()
  def layer(dim):return nn.Sequential(nn.Linear(dim,h),nn.LayerNorm(h),nn.ReLU(),nn.Dropout(drop))
  self.first=layer(z.shape[1]);self.second=layer(h*{'GCN':1,'SAGE':2,'BWGNN':3}[kind]);self.out=nn.Linear(h,1)
 def forward(self,batch):
  h=self.first(batch[0])
  if kind=='BWGNN':
   _,mid,last,me,near=batch
   u=h[me];v=last@h[near];w=last@(mid@h)
   h=T.cat([.75*(u+2*v+w),1.5*(u-w),.75*(u-2*v+w)],1)
  elif kind=='SAGE':h=T.cat([h[batch[2]],batch[1]@h],1)
  else:h=batch[1]@h
  return self.out(self.second(h)).flatten()
def train(s,cfg,m,epochs,decay=False,model=None):
 h,drop,lr,pos=cfg
 T.manual_seed(s)
 if model is None:model=Net(h,drop)
 else:lr*=.15
 opt=T.optim.AdamW(model.parameters(),lr=lr,weight_decay=.001)
 scheduler=T.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=lr*.05)
 graph=batch(m)
 weight=.95**(int(t[m].max())-t[m].astype(int)) if decay else np.ones(m.sum())
 loss=nn.BCEWithLogitsLoss(weight=T.tensor(weight/weight.mean(),dtype=T.float32),pos_weight=T.tensor(float(pos)))
 target=T.tensor(y[m],dtype=T.float32)
 for epoch in range(epochs):
  model.train();opt.zero_grad()
  val=loss(model(graph),target);val.backward();opt.step();scheduler.step()
 return model.eval()
@T.no_grad()
def score(model,m):return model(batch(m)).sigmoid().numpy()
grid=[(16,.15,.01,2),(24,.3,.006,4),(16,.4,.005,1),(32,.2,.01,4),(24,.1,.003,8),(16,.25,.015,1)]
for kind in ['GCN','SAGE','BWGNN']:
 G=S if kind=='SAGE' else B
 z={'GCN':lambda:B@x,'SAGE':lambda:np.c_[x,S@x],'BWGNN':lambda:x}[kind]().astype('f')
 log=R/(kind+'_search.csv')
 rows=pd.read_csv(log).values.tolist() if log.exists() else []
 for cfg in grid[len(rows):]:
  m=train(42,cfg,a,100)
  c,f=threshold(score(m,v))
  rows.append([*cfg,c,f])
  pd.DataFrame(rows,columns='width dropout lr positive cutoff validationF1'.split()).to_csv(log,index=False)
  print(kind,len(rows),f,flush=True)
 cfg=grid[np.argmax([r[-1] for r in rows])]
 for s in seeds:
  for decay in ([False,True] if kind=='GCN' else [False]):
   name='deep'+kind+('Decay' if decay else '')
   if (R/f'{name}-{s}.csv.gz').exists() and (not decay or (R/f'gnnShift-{s}.csv.gz').exists()):continue
   c=threshold(score(train(s,cfg,a,100,decay),v))[0]
   model=train(s,cfg,b,100,decay)
   init=score(model,q);save(name,s,init,c)
   if decay:
    for method,when in [('gnnEvery',range(35,49)),('gnnShift',shift)]:
     curr=copy.deepcopy(model);pred=init.copy()
     for k in when:
      curr=train(s+k,cfg,(y>=0)&(t<=k)&(t>k-4),4,True,curr)
      future=q&(t>k)&(t<=min([l for l in when if l>k]+[49]))
      pred[future[q]]=score(curr,future)
     save(method,s,pred,c,len(when))
   print(name,s,flush=True)
