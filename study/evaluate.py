from pathlib import Path
import pandas as pd,numpy as np,json
from sklearn.metrics import *
out=Path(__file__).parent
frames=[];events=[]
for f in out.glob('*/result.json'):
    df=pd.read_csv(f.parent/'preds.csv')
    frames.append(df)
    assert abs(f1_score(df.label,df.pred)-json.loads(f.read_text())['f1'])<1e-7
truth=frames[0].set_index('node_id').label
for f in out.glob('*/done'):
    df=pd.concat([pd.read_csv(f.parent/f'{i}.csv') for i in range(35,50)])
    df['label']=df.node_id.map(truth)
    frames.append(df)
    events.append(pd.read_csv(f.parent/'events.csv').assign(seed=df.seed.iloc[0],policy=df.policy.iloc[0]))
keys=['model','policy','seed']
allp=pd.concat(frames,ignore_index=True)
assert not allp.duplicated(keys+['node_id']).any() and allp.risk.between(0,1).all()
rows=[]
for key,g in allp.groupby(keys):
    assert set(g.period)==set(range(35,50)) and g.set_index('node_id').label.sort_index().equals(truth.sort_index())
    for period,z in [(0,g),*g.groupby('period')]:
        y,p,s=z.label,z.pred,z.risk
        both=y.nunique()==2
        rows.append([*key,period,len(y),sum(y),accuracy_score(y,p),precision_score(y,p,zero_division=np.nan),recall_score(y,p,zero_division=np.nan),f1_score(y,p,zero_division=np.nan) if sum(y) else np.nan,roc_auc_score(y,s) if both else np.nan,average_precision_score(y,s) if sum(y) else np.nan])
m=pd.DataFrame(rows,columns=keys+'period n fraud accuracy precision recall f1 auc ap'.split())
worst=m[m.period>0].dropna(subset=['f1']).sort_values('f1').drop_duplicates(keys)[keys+['period','fraud','f1']]
worst.to_csv(out/'worst.csv',index=False)
summary=m[m.period==0].merge(worst[keys+['f1']].rename(columns={'f1':'worst'}),on=keys)
if events:
    e=pd.concat(events)
    e.to_csv(out/'drift_results.csv',index=False)
    summary=summary.merge(e.groupby(['policy','seed'])[['update','seconds']].sum().reset_index(),how='left').fillna({'update':0,'seconds':0})
allp.to_csv(out/'preds.csv',index=False)
m.to_csv(out/'metrics.csv',index=False)
summary.to_csv(out/'ablation_results.csv',index=False)
g=summary.groupby(keys[:2])[summary.columns[6:]]
g.agg(['mean','std']).to_csv(out/'model_comparison.csv')
print(len(frames),g.mean().round(4).to_string())
