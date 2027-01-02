"""Score the public prediction tables. Does not require raw data or training."""
from pathlib import Path
from itertools import product
import pandas as pd
import numpy as np
from sklearn.metrics import precision_recall_curve,roc_auc_score,auc,average_precision_score
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
KEY=['tx_id','period','seed','label']
SEEDS={42,123,2026,7,314,999}
COST={'every1':14,'every2':7,'every3':4,'every5':2,'shift25':11,'shift50':8,'gnnEvery':14,'gnnShift':11,'even8':8,'even11':11}
for n in [43,93,187,165,166]:
 for method in ['every1','shift25']:COST[f'x{n}{method}']=COST[method]
def load():
 frames=[]
 for p in ['GR3_predictions.csv.gz','GR3_extensions.csv.gz']:
  f=pd.read_csv(ROOT/p,float_precision='round_trip')
  assert len(f)==100020 and set(f.seed)==SEEDS and not f.duplicated(['tx_id','seed']).any()
  assert f.groupby('tx_id').size().eq(6).all() and f.groupby('tx_id')[['period','label']].nunique().eq(1).all().all()
  assert set(f.period)==set(range(35,50)) and set(f.label)=={0,1}
  assert f.groupby('seed').label.sum().eq(1083).all()
  frames.append(f.set_index(KEY).sort_index())
 assert frames[0].index.equals(frames[1].index)
 return pd.concat(frames,axis=1,verify_integrity=True).reset_index()
def methods(f):return sorted(c[:-5] for c in f if c.endswith('_risk'))
def validate(f,name):
 z=f[name+'_risk'];c=f[name+'_cutoff']
 assert z.between(0,1).all() and c.between(0,1).all()
 assert (f[name+'_pred']==(z>=c)).all(),name
def signflip(diff):
 diff=np.array(diff,dtype=float)
 assert len(diff)==6
 return np.mean(abs(np.array(list(product([-1,1],repeat=6)))@diff)>=abs(diff.sum())-1e-12)
def score(y,p):
 tp=int(np.sum(y*p)); actual=int(y.sum()); alerts=int(p.sum())
 return [np.mean(y==p),tp/max(1,alerts),tp/max(1,actual),2*tp/max(1,alerts+actual),actual,alerts,tp]
def analyze(f):
 rows=[];periods=[]
 for name in methods(f):
  validate(f,name)
  for s,g in f.groupby('seed'):
   y=g.label.to_numpy();p=g[name+'_pred'].to_numpy();z=g[name+'_risk'].to_numpy()
   t=g.period.to_numpy();late=t>=43
   prec,rec,_=precision_recall_curve(y,z)
   cost=COST.get(name,int(name=='combined' and s==42))
   rows.append([name,s,cost,*score(y,p),average_precision_score(y,z),auc(rec,prec),roc_auc_score(y,z),score(y[late],p[late])[3]])
   for k in range(35,50):
    ix=t==k
    periods.append([name,s,k,*score(y[ix],p[ix])])
 fields='accuracy precision recall F1 positives alerts TP'.split()
 runs=pd.DataFrame(rows,columns=['method','seed','refits',*fields,'AP','PR_AUC','ROC_AUC','lateF1'])
 per=pd.DataFrame(periods,columns=['method','seed','period',*fields])
 avg=runs.drop(columns='seed').groupby('method').mean()
 avg['sdF1']=runs.groupby('method').F1.std()
 late=per[per.period>=43].pivot_table(index='method',columns='period',values='F1')
 tests=[]
 for method,ref,metric in [('shift25','every1','F1'),('shift25','even11','F1'),('shift50','even8','F1'),('combined','fixed','F1'),('decay','fixed','F1'),('deepGCNDecay','deepGCN','F1'),('gnnShift','gnnEvery','F1'),('budget0','fixed','lateF1'),('budget2','fixed','lateF1'),('shift25','fixed','F1')]:
  w=runs.pivot(index='seed',columns='method',values=metric)
  d=w[method]-w[ref]
  tests.append([method,ref,metric,d.mean(),signflip(d)])
 test=pd.DataFrame(tests,columns=['method','reference','metric','difference','p'])
 test['adjusted']=(test.p*len(test)).clip(upper=1)
 return {'scores':avg.reset_index(),'late':late.reset_index(),'seed_scores':runs,'period_scores':per,'paired':test}
if __name__=='__main__':
 import sys
 for name,result in analyze(load()).items():
  file=HERE/(name+'.csv')
  if '--write' in sys.argv:result.to_csv(file,index=False)
  else:
   result.columns=result.columns.map(str).rename(None)
   pd.testing.assert_frame_equal(result,pd.read_csv(file),check_dtype=False,rtol=1e-10,atol=1e-12)
  print(name,len(result),'OK')
