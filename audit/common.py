from pathlib import Path
import numpy as np, pandas as pd, sys
from sklearn.metrics import precision_recall_curve
R=Path(__file__).resolve().parent
base=Path(sys.argv[1]).resolve()
d=np.load(sys.argv[2])
y,t,ids=[d[k] for k in ['y','time_step','tx_id']]
X=d['x_graph'][:,np.r_[0:21,93:114,186]].copy()
names=['f'+str(i) for i in range(2,23)]
names+=['incoming_'+i for i in names]+['log_degree']
a,v,b,q=[d[k+'_mask'] for k in ['train','validation','final_train','test']]
seeds=[42,123,2026,7,314,999]
psi=pd.read_csv(base/'study/psi.csv',index_col=0).values
ks=pd.read_csv(base/'study/ks.csv',index_col=0).values
cut=np.quantile(psi[:6],.9,axis=0)
def threshold(z,h=v):
 p,r,c=precision_recall_curve(y[h],z)
 f=2*p*r/(p+r+1e-12)
 i=f[:-1].argmax()
 return c[i],f[i]
def save(name,s,z,c,count=0):
 frame=pd.DataFrame(dict(period=t[q],tx_id=ids[q],label=y[q],risk=z,pred=(z>=c).astype(int),threshold=c,refits=count))
 assert len(frame)==16670 and np.isfinite(z).all()
 frame.to_csv(R/f'{name}-{s}.csv.gz',index=False)
def weights(x,m):
 # Similarity to the most recent training snapshot, using only training data.
 mu=x[m].mean(0); sd=x[m].std(0)+1e-6
 center=x[m & (t==t[m].max())].mean(0)
 w=np.exp(-np.minimum(4,np.mean(np.abs((x[m]-center)/sd),axis=1)))
 return w/w.mean()
