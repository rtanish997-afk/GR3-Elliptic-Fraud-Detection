from common import *
from itertools import combinations,product
from pathlib import Path
out=R/"review"
out.mkdir(exist_ok=True)
from xgboost import XGBClassifier,DMatrix
def fit(x,m,s,w=None):
 return XGBClassifier(n_estimators=120,max_depth=5,learning_rate=.08,subsample=.85,colsample_bytree=.85,n_jobs=3,random_state=s,tree_method='hist').fit(x[m],y[m],sample_weight=w)
def read(path):
 model=XGBClassifier(n_jobs=3)
 model.load_model(path)
 model.set_params(n_jobs=3)
 return model
def run(s):
 old=s in seeds[:3]
 folder=base/'checkpoints'
 saved=pd.read_csv(R/f'fixed-{s}.csv.gz')
 z=saved.risk.values
 c=saved.threshold.iloc[0]
 assert np.array_equal(saved.tx_id,ids[q])
 policies={'every'+str(n):list(range(34+n,49,n)) for n in [1,2,3,5]}
 for j in [90,75,50,25]:
  flag=np.ones(21,bool)
  for mat in (psi,ks):
   avg=mat.mean(1)
   flag &= avg>np.quantile(avg[:6],j/100)
  policies['shift'+str(j)]=[k for k in range(35,49) if flag[k-29]]
 cache={}
 for k in range(35,49):
  p=psi[k-29]; mask=p<=cut; mask[np.argsort(p)[:22]]=True
  if old: model=read(folder/f'every_{s}/after_{k}.ubj')
  else:
   recent=np.flatnonzero((y>=0)&(t<=k)&(t>k-4))
   past=np.flatnonzero((y>=0)&(t<=k-4))
   ix=np.r_[recent,np.random.default_rng(s+k).choice(past,1500,replace=False)]
   model=fit(X[:,mask],ix,s,.93**(k-t[ix].astype(int)))
  assert model.n_features_in_==mask.sum()
  cache[k]=model.predict_proba(X[q][:,mask])[:,1]
 cache[34]=z
 for n in [8,11]:
  times=34+np.rint(np.arange(1,n+1)*15/(n+1)).astype(int)
  risk=z.copy()
  for k in times:
   h=t[q]>k;risk[h]=cache[k][h]
  save('even'+str(n),s,risk,c,n)
for s in seeds:run(s)
