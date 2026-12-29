from baseline import *
import torch as tr
from torch import nn
tr.set_num_threads(4)
def wave(x,S):
    z=S(x)
    w=S(z)
    return tr.cat([.75*(x+2*z+w),1.5*(x-w),.75*(x-2*z+w)],1)
for lam in (0.,.5,1.,1.5,2.):
    u=lam/2
    tr.testing.assert_close(wave(tr.ones(1,1),lambda x:(1-lam)*x),tr.tensor([[3*(1-u)**2,6*u*(1-u),3*u*u]]))
def fit(x,m,h,seed,path):
    tr.manual_seed(seed)
    cutoff=t[h].max()
    keep=t<=cutoff
    i,j=d['edge_index']
    valid=keep[j]
    idx=np.cumsum(keep)-1
    i,j=idx[i[valid]],idx[j[valid]]
    n=int(keep.sum())
    if name!='GraphSAGE':
        i,j=np.r_[i,j,np.arange(n)],np.r_[j,i,np.arange(n)]
        assert np.all(t[keep][i]==t[keep][j])
    deg=np.maximum(1,np.bincount(j,minlength=n))
    val=1/deg[j] if name=='GraphSAGE' else 1/np.sqrt(deg[i]*deg[j])
    A=tr.sparse_coo_tensor(tr.tensor(np.stack([j,i])),tr.tensor(val,dtype=tr.float32),(n,n)).coalesce().to_sparse_csr()
    S=lambda z:tr.sparse.mm(A,z)
    data=tr.tensor(x[keep])
    k=16
    if name=='GraphSAGE':data=tr.cat([data,S(data)],1)
    if name=='GCN':data=S(data)
    model=nn.ModuleList([nn.Linear(data.size(1),k),nn.Linear(k*{'GCN':1,'GraphSAGE':2,'BWGNN':3}[name],1)])
    def forward():
        z=model[0](data).relu()
        z=S(z) if name=='GCN' else tr.cat([z,S(z)],1) if name=='GraphSAGE' else wave(z,S)
        return model[1](z).flatten()
    mask=tr.tensor(m[keep])
    target=tr.tensor(y[m],dtype=tr.float32)
    assert target.min()>=0
    opt=tr.optim.Adam(model.parameters(),lr=.015,weight_decay=.0001)
    file=path.with_suffix('.pt')
    epochs=30
    if not file.exists():
        for epoch in range(epochs):
            opt.zero_grad()
            loss=nn.functional.binary_cross_entropy_with_logits(forward()[mask],target,pos_weight=tr.tensor(4.))
            assert tr.isfinite(loss)
            loss.backward()
            opt.step()
            if epoch in (0,29): print(path,epoch,loss.item(),flush=True)
        before=forward().detach()
        tr.save(model.state_dict(),file)
    model.load_state_dict(tr.load(file,weights_only=True))
    with tr.no_grad():
        scores=forward()
        if 'before' in locals():tr.testing.assert_close(before,scores)
        return scores[tr.tensor(h[keep])].sigmoid().numpy(),dict(hidden=k,epochs=epochs,lr=.015,pos_weight=4,seed=seed)
for name in ['GCN','GraphSAGE','BWGNN']:
    run(name,fit)
