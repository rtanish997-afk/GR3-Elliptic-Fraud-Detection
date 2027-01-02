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
from sklearn.metrics import f1_score,precision_score,recall_score,accuracy_score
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

root=Path(__file__).resolve().parent
data=pd.read_csv(sys.argv[1],usecols=['u','i','ts','label'],dtype=np.int32)
assert len(data)==4300999 and set(data.ts)==set(range(1,822))
df=prepare(data)
assert df.index.is_unique
x=df[FEATURES].values.astype('f')
t=df.day.values
y=df.label.values
rows=[]
for s in [42,123,2026,7,314,999]:
 folder=Path(sys.argv[2 if s in [42,123,2026] else 3])
 scores=[]
 for stage,lo,hi in [('dev',493,656),('final',657,821)]:
  model=XGBClassifier(n_jobs=3)
  model.load_model(folder/f'{stage}_{s}.ubj')
  h=(t>=lo)&(t<=hi)
  risk=model.predict_proba(x[h])[:,1]
  if stage=='dev':
   p,r,c=precision_recall_curve(y[h],risk)
   cutoff=c[(2*p*r/(p+r+1e-12))[:-1].argmax()]
  else:
   pred=risk>=cutoff
   assert h.sum()==66517 and y[h].sum()==337
   for first,last in [(657,711),(712,766),(767,821),(657,821)]:
    w=(t[h]>=first)&(t[h]<=last)
    z=y[h][w];b=pred[w]
    rows.append([s,first,last,len(z),z.sum(),(b*z).sum(),b.sum(),accuracy_score(z,b),precision_score(z,b,zero_division=0),recall_score(z,b),f1_score(z,b),cutoff])
results=pd.DataFrame(rows,columns='seed first last users positives caught alerts accuracy precision recall f1 cutoff'.split())
previous=pd.read_csv(sys.argv[4])
assert np.allclose(results.query('first==657 and last==821').sort_values('seed').f1.values,previous.sort_values('seed').f1.values)
results.to_csv(root/'DGraph_windows.csv',index=False)
print(results.groupby(['first','last']).mean().to_string())
