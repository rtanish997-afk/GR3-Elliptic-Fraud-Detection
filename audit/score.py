"""Recompute pooled and period-level metrics. Exports contain aggregates only."""
from pathlib import Path
import argparse, json, zipfile
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_curve, average_precision_score, auc

ROOT=Path(__file__).resolve().parents[1]
keys=['model','policy','seed']
def metrics(g):
    y,p,s=[g[k].to_numpy() for k in ('label','pred','risk')]
    n=len(g); pos=int(y.sum()); flagged=int(p.sum())
    tp=int(np.sum(y*p)); fp=flagged-tp; fn=pos-tp; tn=n-tp-fp-fn
    ap=area=roc=np.nan
    if pos:
        pr,re,_=precision_recall_curve(y,s)
        area=auc(re,pr)
        ap=average_precision_score(y,s)
        np.testing.assert_allclose(ap,-np.dot(np.diff(re),pr[:-1]),atol=1e-12)
        if pos<n: roc=roc_auc_score(y,s)
    return dict(n=n,fraud=pos,tp=tp,fp=fp,fn=fn,tn=tn,alerts=flagged,mean_risk=s.mean(),
                accuracy=(tn+tp)/n,precision=tp/flagged if flagged else np.nan,
                recall=tp/pos if pos else np.nan,f1=2*tp/(pos+flagged) if pos else np.nan,
                ap=ap,pr_auc=area,roc_auc=roc)

def check(frame,runs):
    assert len(frame)==16670*runs
    assert set(frame.seed)=={42,123,2026} and set(frame.period)==set(range(35,50))
    assert frame.risk.between(0,1).all() and frame.pred.isin([0,1]).all()
    assert frame.label.isin([0,1]).all() and not frame.duplicated(keys+['node_id']).any()
    assert not frame[keys+['node_id']].isna().any().any()
    group=frame.groupby(keys)
    assert len(group)==runs and (group.size()==16670).all() and (group.label.sum()==1083).all()
    assert frame.node_id.nunique()==16670 and (frame.groupby('node_id')[['period','label']].nunique()==1).all().all()

def compare(pred,ref):
    idx=keys+['node_id']
    a=pred.set_index(idx).sort_index()
    b=ref.set_index(idx).sort_index()
    assert a.index.equals(b.index)
    for col in ('period','label','pred'): np.testing.assert_array_equal(a[col],b[col])
    diff=(a.risk-b.risk).abs().max()
    assert diff<1e-5
    return dict(rows=len(a),different_classes=0,max_probability_delta=float(diff))

def score(pred,full,out,cloud=None,replay=None):
    out.mkdir(exist_ok=True,parents=True)
    original=pd.read_csv(pred)
    check(original,45)
    frame=pd.concat([original,pd.read_csv(full)],ignore_index=True)
    check(frame,48)
    main=original[original.policy.isin(['fixed','combined','every'])]
    checks={}
    for name,path in [('kaggle',cloud),('replay',replay)]:
        if path:
            with zipfile.ZipFile(path) as z: other=pd.read_csv(z.open('predictions.csv'))
            check(other,18)
            checks[name]=compare(main,other)
    print(checks,flush=True)
    if checks: (out/'agreement.json').write_text(json.dumps(checks,indent=2))
    events=pd.read_csv(ROOT/'study/drift_results.csv')
    assert not events.duplicated(['policy','seed','period']).any()
    rows=[]
    for k,g in frame.groupby(keys):
        for step,z in [(0,g),*g.groupby('period')]:
            rows.append(dict(zip(keys,k),period=step,**metrics(z)))
    table=pd.DataFrame(rows)
    before=table[table.model!='BWGNN_full'].set_index(keys+['period']).sort_index()
    for origin,tol in [('study',1e-10),('kaggle',1e-5)]:
        ref=pd.read_csv(ROOT/origin/'metrics.csv').rename(columns={'auc':'roc_auc'}).set_index(keys+['period']).sort_index()
        assert len(ref)==720 and ref.index.equals(before.index)
        for col in ref:
            np.testing.assert_allclose(before[col],ref[col],rtol=0,atol=tol if col in ['ap','roc_auc'] else 1e-10,equal_nan=True)
    pooled=table[table.period==0].copy()
    periods=table[table.period>0].copy()
    periods=periods.merge(events,on=['policy','seed','period'],how='left',validate='many_to_one')
    for field in ['update','drift']: periods[field]=periods[field].eq(True)
    periods['seconds']=periods.seconds.fillna(0.)
    matched=periods.error.notna()
    np.testing.assert_allclose(periods.loc[matched,'error'],1-periods.loc[matched,'accuracy'],atol=1e-12)
    eligible=periods[periods.fraud>0]
    worst=eligible[eligible.f1==eligible.groupby(keys).f1.transform('min')].copy()
    worst[keys+['period','n','fraud','tp','fp','fn','f1']].to_csv(out/'worst.csv',index=False)
    record=worst.groupby(keys).agg(worst_f1=('f1','min'),worst_periods=('period',lambda p:'|'.join(map(str,p))))
    costs=periods.groupby(keys).agg(refits=('update','sum'),refit_seconds=('seconds','sum'))
    pooled=pooled.join(record,on=keys).join(costs,on=keys)
    pooled.to_csv(out/'seeds.csv',index=False)
    periods.to_csv(out/'periods.csv',index=False)
    cols=['accuracy','precision','recall','f1','ap','pr_auc','roc_auc','worst_f1','refits','refit_seconds']
    group=pooled.groupby(keys[:2])[cols].agg(['mean','std'])
    group.columns=['_'.join(c) for c in group.columns]
    group=group.reset_index()
    group.to_csv(out/'comparison.csv',index=False)
    shift=pd.read_csv(ROOT/'study/features.csv')
    shift['feature']=[f'f{i+2}' if i<21 else (f'incoming_f{i-19}' if i<42 else 'log_degree') for i in shift['index']]
    shift.to_csv(out/'stability.csv',index=False)
    eras=[]
    for k,x in frame.groupby(keys):
        for when,z in [('35-42',x[x.period<43]),('43-49',x[x.period>=43])]:
            eras.append(dict(zip(keys,k),window=when,**metrics(z)))
    pd.DataFrame(eras).to_csv(out/'windows.csv',index=False)
    print(group[group.policy.isin(['fixed','combined','every'])].round(5).to_string(index=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preds',type=Path,default=ROOT/'private_test/preds.csv')
    parser.add_argument('--full',type=Path,default=ROOT/'private_test/full/full_predictions.csv')
    parser.add_argument('--out',type=Path,default=ROOT/'private_test/recalculated')
    parser.add_argument('--kaggle-zip',type=Path)
    parser.add_argument('--replay-zip',type=Path)
    a=parser.parse_args()
    score(a.preds,a.full,a.out,a.kaggle_zip,a.replay_zip)
