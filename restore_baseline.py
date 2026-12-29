"""Reconstruct the original XGBoost input archive without exposing row data.
Default uses final checkpoints. The optional --train flag starts a new fit.
"""
from pathlib import Path
import argparse, json, tempfile, time, zipfile
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, precision_recall_curve, average_precision_score, roc_auc_score
from xgboost import XGBClassifier
from src.baseline_utils import load_data, SEEDS

def inputs(d):
    local=d['x_local'][:,:21]
    src,dst=d['edge_index']
    degree=np.bincount(dst,minlength=len(local))
    sums=np.column_stack([np.bincount(dst,weights=col[src],minlength=len(local)) for col in local.T])
    return np.column_stack([local,sums/np.maximum(1,degree[:,None]),np.log1p(degree)]).astype('f')

def run(path, train):
    if path.exists():
        raise FileExistsError(f'{path} already exists. Choose a fresh output path.')
    d=load_data()
    x=inputs(d)
    y,t=d['y'],d['time_step']
    a,v,b,q=[d[key+'_mask'] for key in ['train','validation','final_train','test']]
    pred,rows=[],[]
    with tempfile.TemporaryDirectory() as folder:
        base=Path(folder)
        for seed in SEEDS:
            saved=Path(__file__).parent/'checkpoints'/f'XGBoost_{seed}'
            params=json.loads((saved/'result.json').read_text())
            model=XGBClassifier(**params['config'])
            if train:
                dev=XGBClassifier(**params['config']).fit(x[a],y[a])
                p,r,c=precision_recall_curve(y[v],dev.predict_proba(x[v])[:,1])
                cut=float(c[np.argmax((2*p*r/(p+r+1e-12))[:-1])])
                start=time.perf_counter()
                model.fit(x[b],y[b])
                elapsed=time.perf_counter()-start
            else:
                model.load_model(saved/'final.ubj')
                cut=params['threshold']
                elapsed=params['train_seconds']
            model.save_model(base/f'xgboost_seed_{seed}.ubj')
            risk=model.predict_proba(x[q])[:,1]
            guess=(risk>=cut).astype(int)
            truth=y[q]
            pred.append(pd.DataFrame(dict(node_id=d['tx_id'][q],period=t[q],seed=seed,label=truth,risk=risk,prediction=guess)))
            rows.append(dict(model='XGBoost',seed=seed,period='overall',n=len(truth),fraud=int(truth.sum()),threshold=cut,
                             accuracy=accuracy_score(truth,guess),precision=precision_score(truth,guess),recall=recall_score(truth,guess),
                             f1=f1_score(truth,guess),average_precision=average_precision_score(truth,risk),roc_auc=roc_auc_score(truth,risk),train_seconds=elapsed))
            if not train:
                np.testing.assert_allclose(rows[-1]['f1'],params['f1'],atol=1e-6)
        pd.concat(pred).to_csv(base/'predictions.csv',index=False)
        pd.DataFrame(rows).to_csv(base/'metrics.csv',index=False)
        with zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED) as archive:
            for f in base.iterdir(): archive.write(f,f.name)
        print(pd.DataFrame(rows)[['seed','accuracy','precision','recall','f1']])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train',action='store_true',help='Refit development and final XGBoost models in a temporary directory')
    parser.add_argument('--output',type=Path,default=Path('GR3_XGBoost_Results.zip'))
    args=parser.parse_args()
    run(args.output,args.train)
