"""DGraph-Fin TGN source-user study. One example per user, grouped by first source day.
Download ml_dgraphfin.csv from chenxi1228/dgraphfin-tgn-style (CC BY-NC-SA 4.0).
See https://github.com/chenxi1228/SPEED/blob/main/DGraphFin2TGN.py for label construction.
No assumption of transaction fraud or individual label arrival dates is implied.
"""
from pathlib import Path
import sys,hashlib,json,argparse
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import precision_recall_curve
from score import metrics
ROOT=Path(__file__).resolve().parents[1]
FEATURES=['edges','unique_targets','prior_mean','prior_max','new_fraction']

def prepare(a):
    assert not a.isna().any().any() and a.ts.is_monotonic_increasing
    assert (a.groupby('u').label.nunique()==1).all()
    # Block update: all same-day edges see the same past, independently of input order.
    idx=a.i.to_numpy()
    degree=np.zeros(int(idx.max())+1,dtype=np.int32)
    count=np.empty(len(a),dtype=np.int32)
    offsets=np.r_[0,np.flatnonzero(np.diff(a.ts))+1,len(a)]
    for lo,hi in zip(offsets[:-1],offsets[1:]):
        j=idx[lo:hi]
        count[lo:hi]=degree[j]
        np.add.at(degree,j,1)
    a=a.assign(prior=count,fresh=(count==0))
    eligible=(a.ts==a.groupby('u').ts.transform('min')) & a.label.isin([0,1])
    return a[eligible].groupby('u').agg(day=('ts','min'),label=('label','first'),edges=('i','size'),
          unique_targets=('i','nunique'),prior_mean=('prior','mean'),prior_max=('prior','max'),
          new_fraction=('fresh','mean'))

def run(file,dest,weights,fit=False):
    a=pd.read_csv(file,usecols=['u','i','ts','label'],dtype=np.int32)
    assert len(a)==4300999 and set(a.ts)==set(range(1,822))
    df=prepare(a)
    assert df.index.is_unique
    x=df[FEATURES].to_numpy(dtype='f')
    y=df.label.to_numpy()
    t=df.day.to_numpy()
    tr=t<=492; va=(t>=493)&(t<=656); te=t>=657
    assert np.all(tr.astype(int)+va.astype(int)+te.astype(int)==1)
    dest.mkdir(parents=True,exist_ok=True);weights.mkdir(parents=True,exist_ok=True)
    split=[]
    for stage,k in [('train',tr),('validation',va),('refit',~te),('test',te)]:
        split.append(dict(stage=stage,start=int(t[k].min()),end=int(t[k].max()),users=int(k.sum()),positives=int(y[k].sum())))
    pd.DataFrame(split).to_csv(dest/'dgraph_split.csv',index=False)
    print(split,flush=True)
    results=[]
    for seed in (42,123,2026):
        def load(stage,k):
            path=weights/f'{stage}_{seed}.ubj'
            m=XGBClassifier(max_depth=4,n_estimators=80,learning_rate=.08,subsample=.85,colsample_bytree=.85,n_jobs=4,tree_method='hist',random_state=seed)
            if not path.exists():
                if not fit: raise FileNotFoundError(path)
                m.fit(x[k],y[k])
                m.save_model(path)
            m.load_model(path)
            return m
        dev=load('dev',tr)
        p,r,c=precision_recall_curve(y[va],dev.predict_proba(x[va])[:,1])
        threshold=float(c[np.argmax((2*p*r/(p+r+1e-12))[:-1])])
        final=load('final',~te)
        risk=final.predict_proba(x[te])[:,1]
        z=pd.DataFrame(dict(label=y[te],risk=risk,pred=(risk>=threshold).astype(int)))
        row=dict(seed=seed,threshold=threshold,**metrics(z))
        results.append(row)
        print(row,flush=True)
    pd.DataFrame(results).to_csv(dest/'dgraph_scores.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('file',type=Path)
    p.add_argument('--out',type=Path,default=ROOT/'private_test/recalculated')
    p.add_argument('--weights',type=Path,default=ROOT/'checkpoints/DGraph')
    p.add_argument('--fit-missing',action='store_true')
    a=p.parse_args()
    run(a.file,a.out,a.weights,a.fit_missing)
