from schedules import *
data=pd.read_csv(sys.argv[3],header=None,dtype={i:np.float32 for i in range(2,167)})
assert data[0].is_unique
data=data.set_index(0).loc[ids]
assert np.array_equal(data[1],t)
for name,start in [('full165',2),('full166',1)]:
 x=data.loc[:,start:].to_numpy(dtype='f')
 for s in seeds:
  c=threshold(fit(x,a,s).predict_proba(x[v])[:,1])[0]
  save(name,s,fit(x,b,s).predict_proba(x[q])[:,1],c)
  print(name,s,flush=True)
