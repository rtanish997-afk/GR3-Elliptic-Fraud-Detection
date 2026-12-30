"""Rebuild the 45 original prediction sets from committed checkpoints. No model fitting.
Usage: python audit/rebuild.py data/raw. All row-level files stay in private_test.
"""
from pathlib import Path
import sys,os,json,subprocess
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parents[1]
raw=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else root/'data/raw'
out=root/'private_test'
out.mkdir(exist_ok=True)
dest=out/'preds.csv'
if dest.exists(): raise SystemExit('Preserve the existing private_test/preds.csv or use a fresh checkout.')
pack=out/'replay_weights.npz'
subprocess.run([sys.executable,str(root/'pack.py'),str(pack)],check=True)
os.environ.update(GR3_INPUT=str(raw),GR3_PARAMS=str(pack),MPLBACKEND='Agg')
os.chdir(out)
notebook=json.loads((root/'GR3_Verify.ipynb').read_text(encoding='utf8'))
executed=json.loads((root/'GR3_Verify_Executed.ipynb').read_text(encoding='utf8'))
def cells(nb):
    return [''.join(c['source']).strip() for c in nb['cells'] if c['cell_type']=='code']
blocks=cells(notebook)
assert blocks==cells(executed) and len(blocks)==8
records=[]
ns={}
def collect(model,policy,seed,prob,cut):
    use=ns['test']
    records.append(pd.DataFrame(dict(dataset='Elliptic',period=ns['t'][use],
        node_id=ns['nodes'].txId.to_numpy()[use],model=model,policy=policy,seed=seed,
        risk=prob,pred=(prob>=cut).astype(int),label=ns['y'][use])))
for i,block in enumerate(blocks[:6]):
    block=block.replace('from IPython.display import display, FileLink','display=print; FileLink=str')
    exec(compile(block,'GR3_Verify.ipynb','exec'),ns)
    if i==3:
        assert callable(ns['evaluate'])
        ns['evaluate']=collect
assert len(records)==45
df=pd.concat(records,ignore_index=True)
assert len(df)==750150 and not df.duplicated(['model','policy','seed','node_id']).any()
df.to_csv(dest,index=False,mode='x')
print('Saved',len(df),'private rows in',dest.name)
