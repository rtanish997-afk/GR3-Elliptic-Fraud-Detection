from common import *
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
 if old:
  initial=read(folder/f'XGBoost_{s}/final.ubj')
  c=pd.read_csv(base/'results/thresholds.csv').query("model=='XGBoost' and seed==@s").saved.iloc[0]
 else:
  c=threshold(fit(X,a,s).predict_proba(X[v])[:,1])[0]
  initial=fit(X,b,s)
 z=initial.predict_proba(X[q])[:,1]
 save('fixed',s,z,c)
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
 for name,times in policies.items():
  pred=z.copy()
  for k in times:
   h=t[q]>k;pred[h]=cache[k][h]
  save(name,s,pred,c,len(times))
 # Rolling calibration on the last four labelled periods with fixed scores.
 scores=initial.predict_proba(X)[:,1]
 moving=np.full(q.sum(),c)
 for k in range(39,50):
  h=q&(t<k)&(t>=k-4)
  moving[t[q]==k]=threshold(scores[h],h)[0]
 save('rolling',s,z,moving)
 for stage,m,h in [('dev',a,v),('final',b,q)]:
  mdl=fit(X,m,s,weights(X,m))
  scores=mdl.predict_proba(X[h])[:,1]
  if stage=='dev': cp=threshold(scores)[0]
  else:save('weighted',s,scores,cp)
 contrib=initial.get_booster().predict(DMatrix(X[q]),pred_contribs=True)[:,:-1]
 pd.DataFrame(abs(contrib),columns=names).groupby(t[q]).mean().to_csv(R/f'importance{s}.csv',index_label='period')
 print('done',s,policies,flush=True)
if __name__=='__main__':
 for s in seeds:
  if not all((R/f'{n}-{s}.csv.gz').exists() for n in ['fixed','every1','every2','every3','every5','shift25','shift50','shift75','shift90','rolling','weighted']) or not (R/f'importance{s}.csv').exists():run(s)
