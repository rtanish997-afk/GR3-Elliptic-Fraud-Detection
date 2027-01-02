from schedules import *
previous=pd.read_csv(R/'GR3_predictions.csv.gz')
shift=[k for k in range(35,49) if all(m[k-29].mean()>np.quantile(m[:6].mean(1),.25) for m in [psi,ks])]
def compare(x,name,s,old):
 if (R/f'{name}shift25-{s}.csv.gz').exists():return
 if old:
  f=previous[previous.seed==s]
  assert np.array_equal(f.tx_id,ids[q])
  c=f[old+'_cutoff'].iloc[0]; init=f[old+'_risk'].values
 else:
  c=threshold(fit(x,a,s).predict_proba(x[v])[:,1])[0]
  init=fit(x,b,s).predict_proba(x[q])[:,1]
  save(name+'fixed',s,init,c)
 z=init.copy();u=init.copy()
 for k in range(35,49):
  past=np.flatnonzero((y>=0)&(t<=k-4))
  ix=np.r_[np.flatnonzero((y>=0)&(t<=k)&(t>k-4)),np.random.default_rng(s+k).choice(past,1500,replace=False)]
  model=fit(x,ix,s,.93**(k-t[ix].astype(int)))
  h=t[q]==k+1
  z[h]=model.predict_proba(x[q][h])[:,1]
  if k in shift:
   j=(t[q]>k)&(t[q]<=min([l for l in shift if l>k]+[49]))
   u[j]=model.predict_proba(x[q][j])[:,1]
 save(name+'every1',s,z,c,14);save(name+'shift25',s,u,c,len(shift))
 print(name,s,flush=True)
for s in seeds:
 if not (R/f'decay-{s}.csv.gz').exists():
  def recent(m):
   w=.95**(int(t[m].max())-t[m].astype(int))
   return w/w.mean()
  c=threshold(fit(X,a,s,recent(a)).predict_proba(X[v])[:,1])[0]
  save('decay',s,fit(X,b,s,recent(b)).predict_proba(X[q])[:,1],c)
for name,x,old in [('x43',X,'fixed'),('x93',d['x_local'],None),('x187',d['x_graph'],None)]:
 for s in seeds:compare(x,name,s,old)
data=pd.read_csv(sys.argv[3],header=None,dtype={i:np.float32 for i in range(2,167)}).set_index(0).loc[ids]
assert np.array_equal(data[1],t)
for j in [165,166]:
 x=data.loc[:,167-j:].to_numpy(dtype='f')
 for s in seeds:compare(x,'x'+str(j),s,'full'+str(j))
