from src.baseline_utils import *
from src.supervised import binary_metrics
from sklearn.metrics import precision_recall_curve
from xgboost import XGBClassifier
import json,time,sys,pandas as pd
out=Path(__file__).resolve().parent
d=load_data()
y,t,ids=[d[k] for k in ('y','time_step','tx_id')]
a,v,b,q=[d[k+'_mask'] for k in ('train','validation','final_train','test')]
from src.fit_transforms import fit as normalize,apply
raw=d['x_graph'][:,np.r_[0:21,93:114,186]]
assert raw.shape==(203769,43)
X,Z=[apply(raw,normalize(raw,t,k)) for k in (28,34)]
assert X.shape==Z.shape==raw.shape
def boost(x,m,h,seed,path):
    cfg=dict(n_estimators=120,max_depth=5,learning_rate=.08,subsample=.85,colsample_bytree=.85,n_jobs=4,random_state=seed,tree_method='hist')
    model=XGBClassifier(**cfg)
    file=path.with_suffix('.ubj')
    if not file.exists():
        model.fit(x[m],y[m])
        before=model.predict_proba(x[h])
        model.save_model(file)
    model.load_model(file)
    scores=model.predict_proba(x[h])
    if 'before' in locals(): np.testing.assert_allclose(before,scores)
    return scores[:,1],cfg
def run(name,fit):
    for seed in SEEDS:
        folder=out/f'{name}_{seed}'
        folder.mkdir(exist_ok=True)
        result=folder/'result.json'
        if result.exists():continue
        start=time.perf_counter()
        s,_=fit(X,a,v,seed,folder/'dev')
        P,R,T=precision_recall_curve(y[v],s)
        threshold=float(T[np.argmax((2*P*R/(P+R+1e-12))[:-1])])
        s,cfg=fit(Z,b,q,seed,folder/'final')
        pred=(s>=threshold).astype(int)
        assert set(t[q])==set(range(35,50))
        df=pd.DataFrame(dict(dataset='Elliptic',period=t[q],node_id=ids[q],model=name,policy='fixed',seed=seed,risk=s,pred=pred,label=y[q]))
        df.to_csv(folder/'preds.csv',index=False)
        res=dict(binary_metrics(y[q],s,np.ones(len(s),bool),threshold),accuracy=float((pred==y[q]).mean()),threshold=threshold,seconds=time.perf_counter()-start,config=cfg)
        result.write_text(json.dumps(res,indent=2))
        print(name,seed,res,flush=True)
