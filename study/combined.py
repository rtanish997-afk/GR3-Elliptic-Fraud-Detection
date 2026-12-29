from baseline import *
from scipy.stats import ks_2samp
from zipfile import ZipFile
X=Z=raw
def shift(x):
    A,B=x[-2],x[-1]
    psi=[];ks=[]
    for i,j in zip(A.T,B.T):
        bins=np.r_[-np.inf,np.unique(np.quantile(i,np.arange(.1,1,.1))),np.inf]
        def freq(z):
            c=np.histogram(z,bins)[0]+.5
            return c/c.sum()
        p,r=freq(i),freq(j)
        psi.append(sum((p-r)*np.log(p/r)))
        ks.append(ks_2samp(i,j,method='asymp').statistic)
    return np.array(psi),np.array(ks)
psi,ks=[pd.read_csv(out/f'{key}.csv',index_col=0).values for key in ('psi','ks')]
dr=dict(zip(range(29,50),zip(psi,ks)))
limits=np.quantile(psi[:6].mean(1),.9),np.quantile(ks[:6].mean(1),.9)
cut=np.quantile(psi[:6],.9,axis=0)
pd.DataFrame(psi,index=range(29,50)).to_csv(out/'psi.csv')
pd.DataFrame(ks,index=range(29,50)).to_csv(out/'ks.csv')
for seed in SEEDS:
    base=out/f'XGBoost_{seed}'
    res=json.loads((base/'result.json').read_text())
    th=res['threshold']
    # Auxiliary validation predictor only. Preserve the original Kaggle final fits.
    score,_=boost(raw,a,v,seed,base/'calibration')
    errlim=np.quantile([np.mean((score[t[v]==k]>=th)!=y[v][t[v]==k]) for k in range(29,35)],.9)
    history={}
    saved=pd.read_csv(base/'preds.csv').set_index('node_id')
    for policy in ['combined','combined_no_weight','combined_no_filter','combined_no_replay','combined_delay2']:
        dest=out/f'{policy}_{seed}'
        dest.mkdir(exist_ok=True)
        if (dest/'done').exists():continue
        model=XGBClassifier()
        model.load_model(base/'final.ubj')
        active=np.ones(43,bool)
        logs=[]
        fitted=False
        for k in range(35,50):
            h=q&(t==k)
            tick=time.perf_counter()
            scores=model.predict_proba(Z[h][:,active])[:,1] if fitted else saved.loc[ids[h],"risk"].to_numpy()
            infer=time.perf_counter()-tick
            pred=(scores>=th).astype(int)
            pd.DataFrame(dict(dataset='Elliptic',period=k,node_id=ids[h],model='XGBoost',policy=policy,seed=seed,risk=scores,pred=pred)).to_csv(dest/f'{k}.csv',index=False)
            # Labels arrive at period close, after predictions.
            error=np.mean(pred!=y[h])
            p,s=dr[k]
            drift=p.mean()>limits[0] and s.mean()>limits[1]
            history[k]=error
            observable=history.get(k-2 if policy.endswith('delay2') else k,0)
            update=k<49 and (drift or observable>errlim)
            elapsed=0
            if update:
                tick=time.perf_counter()
                fitted=True
                end=max(34,k-2) if policy.endswith("delay2") else k
                recent=np.flatnonzero((y>=0)&(t<=end)&(t>end-4))
                old=np.flatnonzero((y>=0)&(t<=end-4))
                replay=np.random.default_rng(seed+k).choice(old,min(1500,len(old)),replace=False)
                ix=recent if policy=='combined_no_replay' else np.r_[recent,replay]
                assert t[ix].max()<=end and len(replay)<=1500 and min(y[ix])>=0
                weights=.93**(k-t[ix].astype(int))
                assert weights[t[ix].argmax()]>weights[t[ix].argmin()]
                active=np.ones(43,bool) if policy=='combined_no_filter' else (p<=cut)
                active[np.argsort(p)[:22]]=True
                model=XGBClassifier(**res['config'])
                model.fit(Z[ix][:,active],y[ix],sample_weight=None if policy=='combined_no_weight' else weights)
                elapsed=time.perf_counter()-tick
                model.save_model(dest/f"after_{k}.ubj")
            logs.append(dict(period=k,error=error,error_limit=errlim,observed_error=observable,psi=p.mean(),ks=s.mean(),psi_limit=limits[0],ks_limit=limits[1],drift=drift,update=update,seconds=elapsed,inference=infer,removed_next=np.flatnonzero(~active).tolist()))
        pd.DataFrame(logs).to_csv(dest/'events.csv',index=False)
        (dest/'done').touch()
        print(seed,policy,sum(z['update'] for z in logs),flush=True)
