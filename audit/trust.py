import pandas as pd,numpy as np
from pathlib import Path
from sklearn.metrics import precision_recall_curve,precision_score,recall_score,f1_score,accuracy_score
from xgboost import XGBClassifier
root=Path(__file__).resolve().parent
rows=[]
for name,n in [('Alpha',24186),('OTC',35592)]:
 d=pd.read_csv(root/(name+'.csv')).sort_values('ts',kind='stable')
 assert len(d)==n and set(d.ts)==set(range(136)) and not d.isna().any().any()
 counts=np.zeros((int(d[['u','i']].max().max())+1,6))
 features=[]
 for k,g in d.groupby('ts'):
  u=g.u.values;i=g.i.values
  features.append(np.c_[counts[u],counts[i]])
  for j,idx in [(0,u),(3,i)]:
   np.add.at(counts[:,j],idx,1)
   np.add.at(counts[:,j+1],idx,g.label.values<0)
   np.add.at(counts[:,j+2],idx,g.label.values)
 x=np.vstack(features)
 y=(d.label.values<0).astype(int)
 t=d.ts.values
 a=t<82;v=(t>=82)&(t<109);q=t>=109
 assert t[a].max()<t[v].min() and t[v].max()<t[q].min()
 for seed in [42,123,2026,7,314,999]:
  def fit(m,h):
   return XGBClassifier(max_depth=4,n_estimators=80,learning_rate=.08,subsample=.85,colsample_bytree=.85,n_jobs=2,random_state=seed,tree_method='hist').fit(x[m],y[m]).predict_proba(x[h])[:,1]
  p,r,c=precision_recall_curve(y[v],fit(a,v))
  cutoff=c[np.argmax((2*p*r/(p+r+1e-12))[:-1])]
  pred=fit(~q,q)>=cutoff
  rows.append([name,seed,a.sum(),v.sum(),q.sum(),y[q].sum(),cutoff,accuracy_score(y[q],pred),precision_score(y[q],pred,zero_division=0),recall_score(y[q],pred),f1_score(y[q],pred)])
out=pd.DataFrame(rows,columns='network seed train validation test negative cutoff accuracy precision recall f1'.split())
out.to_csv(root/'trust_scores.csv',index=False)
print(out.groupby('network').mean().to_string())
