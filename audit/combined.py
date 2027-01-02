from schedules import *
for s in seeds:
 raw=pd.read_csv(R/f'fixed-{s}.csv.gz',float_precision='round_trip')
 c=raw.threshold.iloc[0]
 if s in seeds[:3]:
  limit=pd.read_csv(base/'results/thresholds.csv').query("model=='XGBoost' and seed==@s").error_limit.iloc[0]
 else:
  val=fit(X,a,s).predict_proba(X[v])[:,1]
  limit=np.quantile([np.mean((val[t[v]==k]>=c)!=y[v][t[v]==k]) for k in range(29,35)],.9)
 z=raw.risk.values.copy()
 updates=[]
 for k in range(35,49):
  h=t[q]==k
  err=((z[h]>=c)!=y[q][h]).mean()
  drift=psi[k-29].mean()>np.quantile(psi[:6].mean(1),.9) and ks[k-29].mean()>np.quantile(ks[:6].mean(1),.9)
  if drift or err>limit:
   updates.append(k)
   p=psi[k-29];mask=p<=cut;mask[np.argsort(p)[:22]]=True
   if s in seeds[:3]:model=read(base/f'checkpoints/every_{s}/after_{k}.ubj')
   else:
    recent=np.flatnonzero((y>=0)&(t<=k)&(t>k-4))
    past=np.flatnonzero((y>=0)&(t<=k-4))
    ix=np.r_[recent,np.random.default_rng(s+k).choice(past,1500,replace=False)]
    model=fit(X[:,mask],ix,s,.93**(k-t[ix].astype(int)))
   future=t[q]>k
   z[future]=model.predict_proba(X[q][future][:,mask])[:,1]
 save('combined',s,z,c,len(updates))
 print(s,limit,updates,flush=True)
