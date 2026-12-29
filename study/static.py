"""Read named uncompressed DGL v2 NDArrays for static checks without materialising edges."""
import sys,struct
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import f1_score,precision_score,recall_score,accuracy_score,average_precision_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

def tensor(path,offset,key):
    with path.open('rb') as f:
        f.seek(offset-len(key))
        assert f.read(len(key))==key and f.read(8)==bytes.fromhex('3fa1b496f0405edd')
        f.seek(offset+24)
        ndim,kind,bits,lanes=struct.unpack('<IBBH',f.read(8))
        assert ndim in (1,2) and kind in (0,2) and bits==64 and lanes==1
        shape=struct.unpack('<'+'Q'*ndim,f.read(8*ndim))
        assert struct.unpack('<Q',f.read(8))[0]==np.prod(shape)*8
        return np.memmap(path,dtype='<f8' if kind==2 else '<i8',mode='r',offset=f.tell(),shape=shape)
rows=[]
for name,fx,fy in [('tfinance',679755944,679126161),('tsocial',2385629570,2848114839)]:
    path=Path(sys.argv[1])/name
    x=tensor(path,fx,b'feature')
    y=tensor(path,fy,b'label')
    if y.ndim==2:
        assert y.shape[1]==2 and (y.sum(1)==1).all()
        y=y[:,1]
    assert len(y)==len(x) and x.shape[1]==10 and np.isin(y,[0,1]).all()
    idx=np.random.default_rng(42).choice(len(y),min(len(y),200000),replace=False)
    a,b=np.asarray(x[idx],dtype='f'),y[idx]
    print(name,x.shape,np.bincount(b),flush=True)
    for seed in (42,123,2026):
        u,v=train_test_split(np.arange(len(b)),test_size=.2,stratify=b,random_state=seed)
        m=XGBClassifier(n_estimators=120,max_depth=5,learning_rate=.08,n_jobs=3,random_state=seed,tree_method='hist')
        m.fit(a[u],b[u])
        s=m.predict_proba(a[v])[:,1]
        t=b[v]
        r=s>=.5
        rows.append([name,seed,len(idx),len(v),sum(t),accuracy_score(t,r),precision_score(t,r,zero_division=0),recall_score(t,r),f1_score(t,r),average_precision_score(t,s)])
        print(rows[-1],flush=True)
        pd.DataFrame(rows,columns='dataset seed sample test positives accuracy precision recall f1 ap'.split()).to_csv(Path(__file__).with_name('static.csv'),index=False)
