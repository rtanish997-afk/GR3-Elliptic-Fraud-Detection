"""Homogeneous BWGNN, degree 2. Uses only GR3 inputs and chronological masks.
Architecture reference in README. This PyTorch implementation uses no DGL.
Default is inference. --fit-missing trains only absent supplemental checkpoints.
"""
from pathlib import Path
import argparse,json,sys,time
import numpy as np
import pandas as pd
import torch as th
from torch import nn
from sklearn.metrics import precision_recall_curve

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.baseline_utils import load_data
from src.fit_transforms import fit,apply

def adjacency(edges,n):
    i,j=edges
    a=np.r_[i,j,np.arange(n)]
    b=np.r_[j,i,np.arange(n)]
    d=np.bincount(a,minlength=n)
    w=th.tensor(1/np.sqrt(d[a]*d[b]),dtype=th.float32)
    return th.sparse_coo_tensor(th.tensor(np.stack([a,b])),w,(n,n)).coalesce().to_sparse_csr()

def bank(h,A):
    # For L = I - A, the three polynomials below are beta densities on L/2.
    u=th.sparse.mm(A,h)
    v=th.sparse.mm(A,u)
    return th.cat((.75*(h+2*u+v),1.5*(h-v),.75*(h-2*u+v)),dim=1)

class FullBW(nn.Module):
    def __init__(self):
        super().__init__()
        self.incoming=nn.Sequential(nn.Linear(43,16),nn.ReLU(),nn.Linear(16,16),nn.ReLU())
        self.readout=nn.Sequential(nn.Linear(48,16),nn.ReLU(),nn.Linear(16,2))
    def forward(self,x,A):
        return self.readout(bank(self.incoming(x),A))

def graph(d,x,t,mask):
    i,j=d['edge_index']
    assert np.all(t[i]==t[j])
    keep=mask[i]&mask[j]
    ids=np.cumsum(mask)-1
    return th.tensor(x[mask]),adjacency((ids[i[keep]],ids[j[keep]]),int(mask.sum()))

def run(source,out,train):
    th.set_num_threads(4)
    d=load_data(source)
    y,t=d['y'],d['time_step']
    x=d['x_graph'][:,np.r_[0:21,93:114,186]]
    ck=ROOT/'checkpoints/BWGNN_full'
    ck.mkdir(exist_ok=True,parents=True)
    out.mkdir(exist_ok=True,parents=True)
    rows=[]; log=[]; cuts={}
    for phase,end,stop in [('dev',28,34),('final',34,49)]:
        z=apply(x,fit(x,t,end))
        past=t<=end
        future=(t>end)&(t<=stop)
        train_graph=graph(d,z,t,past)
        eval_graph=graph(d,z,t,future)
        train_rows=th.tensor(y[past]>=0)
        known=future&(y>=0)
        labels=th.tensor(y[past][y[past]>=0],dtype=th.long)
        weights=th.tensor([1.,float((labels==0).sum()/(labels==1).sum())])
        for seed in (42,123,2026):
            th.manual_seed(seed)
            m=FullBW()
            path=ck/f'{phase}_{seed}.pt'
            if not path.exists():
                if not train: raise FileNotFoundError(path)
                opt=th.optim.Adam(m.parameters(),lr=.01)
                start=time.perf_counter()
                for epoch in range(30):
                    opt.zero_grad()
                    loss=nn.functional.cross_entropy(m(*train_graph)[train_rows],labels,weight=weights)
                    assert th.isfinite(loss)
                    loss.backward()
                    opt.step()
                    log.append(dict(phase=phase,seed=seed,epoch=epoch+1,loss=float(loss.detach()),elapsed_s=time.perf_counter()-start,train_through=end))
                with path.open('xb') as handle: th.save(m.state_dict(),handle)
                pd.DataFrame(log).to_csv(out/'training.csv',index=False)
            m.load_state_dict(th.load(path,map_location='cpu',weights_only=True))
            m.eval()
            with th.no_grad():
                prob=m(*eval_graph).softmax(1)[:,1].numpy()[y[future]>=0]
            if phase=='dev':
                p,r,c=precision_recall_curve(y[known],prob)
                cuts[seed]=float(c[np.argmax((2*p*r/(p+r+1e-12))[:-1])])
            else:
                pred=(prob>=cuts[seed]).astype(int)
                rows.append(pd.DataFrame(dict(dataset='Elliptic',model='BWGNN_full',policy='fixed',seed=seed,period=t[known],node_id=d['tx_id'][known],risk=prob,pred=pred,label=y[known])))
            print(phase,seed,len(prob),cuts[seed],flush=True)
    pd.concat(rows).to_csv(out/'full_predictions.csv',index=False)
    (out/'thresholds.json').write_text(json.dumps(cuts,indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,default=ROOT/'data/processed/elliptic_preprocessed.npz')
    ap.add_argument('--out',type=Path,default=ROOT/'private_test/full')
    ap.add_argument('--fit-missing',action='store_true')
    args=ap.parse_args()
    run(args.source,args.out,args.fit_missing)
