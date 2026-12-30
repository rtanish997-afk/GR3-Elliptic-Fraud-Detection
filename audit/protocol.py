"""Independent checks of training cutoffs, validation calibration and trigger history."""
from pathlib import Path
import sys,argparse,json
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import precision_recall_curve
from xgboost import XGBClassifier
import torch
from torch.nn import functional as F
from bwgnn import adjacency,bank,FullBW,graph
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.baseline_utils import load_data
from src.fit_transforms import fit,apply
from src.preprocess import sha256, FILES

def compare_dist(a,b):
    psi=[]; ks=[]
    for x,y in zip(a.T,b.T):
        borders=np.unique(np.quantile(x,np.arange(.1,1,.1)))
        def freq(v):
            c=np.bincount(np.searchsorted(borders,v,side='right'),minlength=len(borders)+1)+.5
            return c/c.sum()
        p,q=freq(x),freq(y)
        psi.append(np.dot(p-q,np.log(p/q)))
        ks.append(ks_2samp(x,y,method='asymp').statistic)
    return np.asarray(psi),np.asarray(ks)

def threshold(y,s):
    p,r,t=precision_recall_curve(y,s)
    return float(t[np.argmax((2*p*r/(p+r+1e-12))[:-1])])

def audit(source,rawdir,out,predictions):
    out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(3)
    source_hash=json.loads((ROOT/'study/input_summary.json').read_text())['input_sha256']
    for k,f in FILES.items():
        assert sha256(rawdir/f)==source_hash[k]
    d=load_data(source)
    y,t=d['y'],d['time_step']
    i,j=d['edge_index']
    assert len(i)==234355 and (t[i]==t[j]).all()
    x=d['x_graph'][:,np.r_[0:21,93:114,186]]
    assert x.shape==(203769,43) and np.isfinite(x).all()
    train,val,final,test=[d[k+'_mask'] for k in ('train','validation','final_train','test')]
    assert [m.sum() for m in (train,val,final,test)]==[25207,4687,29894,16670]
    assert np.array_equal(train|val,final) and not (final&test).any()
    assert np.all(y[final|test]>=0)
    for end in (28,34):
        params=fit(x,t,end)
        changed=x.copy()
        changed[t>end]=999.
        alt=fit(changed,t,end)
        for k in params: np.testing.assert_array_equal(params[k],alt[k])
    ref=pd.read_csv(ROOT/'study/drift_results.csv')
    ref['update']=ref['update'].astype(bool)
    assert len(ref)==495
    a=np.array([compare_dist(x[t==k-1],x[t==k]) for k in range(29,50)])
    for field,m in [('psi',a[:,0]),('ks',a[:,1])]:
        np.testing.assert_allclose(m,pd.read_csv(ROOT/f'study/{field}.csv',index_col=0).values,atol=1e-7)
    psi,ks=a[:,0],a[:,1]
    lim=np.quantile(a[:6].mean(2),.90,axis=0)
    cut=np.quantile(psi[:6],.90,axis=0)
    np.testing.assert_allclose(ref.psi_limit,lim[0])
    np.testing.assert_allclose(ref.ks_limit,lim[1])
    z=apply(x,fit(x,t,28))
    A,B=graph(d,z,t,val|(t>=29)&(t<=34))
    # Graph validation can be isolated because every retained edge stays in its period.
    val_all=(t>=29)&(t<=34)
    active=val_all[i]
    idx=val_all.cumsum()-1
    src,dst=idx[i[active]],idx[j[active]]
    n=int(val_all.sum())
    w=1/np.maximum(1,np.bincount(dst,minlength=n))[dst]
    M=torch.sparse_coo_tensor(torch.tensor(np.stack([dst,src])),torch.tensor(w,dtype=torch.float32),(n,n)).coalesce().to_sparse_csr()
    calibration=[]
    fullcuts=json.loads((ROOT/'checkpoints/BWGNN_full/thresholds.json').read_text())
    preds=pd.read_csv(predictions)
    ids=d['tx_id'][test]
    for (_,_,_),g in preds.groupby(['model','policy','seed']):
        r=g.set_index('node_id').loc[ids]
        assert np.array_equal(r.period,t[test]) and np.array_equal(r.label,y[test])
    for seed in [42,123,2026]:
        fd=ROOT/'checkpoints'/f'XGBoost_{seed}'
        tree=XGBClassifier()
        tree.load_model(fd/'calibration.ubj')
        dev=tree.predict_proba(x[val])[:,1]
        saved=json.loads((fd/'result.json').read_text())['threshold']
        # This calibration model was fit locally. The Kaggle development tree was not exported.
        err=np.asarray([((dev[t[val]==k]>=saved)!=y[val][t[val]==k]).mean() for k in range(29,35)])
        max_error=np.quantile(err,.9)
        calibration.append(['XGBoost',seed,saved,threshold(y[val],dev),max_error,'local auxiliary tree'])
        for model in ['GCN','GraphSAGE','BWGNN','BWGNN_full']:
            full=model=='BWGNN_full'
            base=ROOT/'checkpoints'/(model if full else f'{model}_{seed}')
            weights=torch.load(base/(f'dev_{seed}.pt' if full else 'dev.pt'),map_location='cpu',weights_only=True)
            if full:
                net=FullBW()
                net.load_state_dict(weights)
                with torch.no_grad(): prob=net(A,B).softmax(1)[:,1].numpy()
                th=fullcuts[str(seed)]
            else:
                def fc(u,k): return F.linear(u,weights[f'{k}.weight'],weights[f'{k}.bias'])
                v=B@A if model=='GCN' else torch.cat((A,M@A),1) if model=='GraphSAGE' else A
                h=fc(v,0).relu()
                u=B@h if model=='GCN' else torch.cat((h,M@h),1) if model=='GraphSAGE' else bank(h,B)
                prob=fc(u,1).flatten().sigmoid().numpy()
                th=json.loads((base/'result.json').read_text())['threshold']
            calc=threshold(y[val],prob[y[val_all]>=0])
            np.testing.assert_allclose(th,calc,atol=1e-6)
            calibration.append([model,seed,th,calc,None,'saved development weights'])
        for policy,g in ref[ref.seed==seed].groupby('policy'):
            log={}
            for r in g.sort_values('period').itertuples():
                k=r.period
                dpsi,dks=a[k-29].mean(1)
                np.testing.assert_allclose([dpsi,dks],[r.psi,r.ks],atol=1e-7)
                drift=dpsi>lim[0] and dks>lim[1]
                assert drift==r.drift
                log[k]=r.error
                delayed=policy.endswith('delay2')
                observed=log.get(k-2 if delayed else k,0.)
                combined=policy.startswith('combined')
                if combined:
                    np.testing.assert_allclose([r.error_limit,r.observed_error],[max_error,observed],atol=1e-10)
                update=k<49 and (policy=='every' or drift or (combined and observed>max_error))
                assert update==r.update
                if update:
                    end=k-(2 if delayed else 0)
                    old=np.where((y>=0)&(t<=end-4))[0]
                    recent=np.where((y>=0)&(t>end-4)&(t<=end))[0]
                    replay=np.random.default_rng(seed+k).choice(old,min(1500,len(old)),replace=False)
                    assert t[recent].max()<=end and t[replay].max()<=end-4 and len(replay)<=1500
                    mask=psi[k-29]<=cut
                    mask[np.argsort(psi[k-29])[:22]]=True
                    if policy.endswith('no_filter'): mask[:]=True
                    assert np.flatnonzero(~mask).tolist()==json.loads(r.removed_next)
                    assert (ROOT/'checkpoints'/f'{policy}_{seed}'/f'after_{k}.ubj').is_file()
        print(seed,'validation limit',max_error,'saved cutoff',saved,'auxiliary optimum',threshold(y[val],dev),flush=True)
    pd.DataFrame(calibration,columns=['model','seed','saved','recalculated','error_limit','source']).to_csv(out/'thresholds.csv',index=False)
    print('Checked input hashes, split masks, transforms, 21 shift comparisons and 495 update decisions.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'data/processed/elliptic_preprocessed.npz')
    p.add_argument('--raw',type=Path,default=ROOT/'data/raw')
    p.add_argument('--out',type=Path,default=ROOT/'private_test/recalculated')
    p.add_argument('--preds',type=Path,default=ROOT/'private_test/preds.csv')
    args=p.parse_args()
    audit(args.source,args.raw,args.out,args.preds)
