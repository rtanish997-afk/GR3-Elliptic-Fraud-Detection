"""Run the verification cells as a Python script on a local machine."""
from pathlib import Path
import argparse, subprocess, sys, os, json
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('raw',type=Path,nargs='?',default=root/'data/raw')
parser.add_argument('--out',type=Path,default=root/'private_test')
args=parser.parse_args()
target=args.out.resolve()
target.mkdir(exist_ok=True,parents=True)
params=target/'GR3_parameters.npz'
subprocess.run([sys.executable,str(root/'pack.py'),str(params)],check=True)
os.environ.update(GR3_INPUT=str(args.raw.resolve()),GR3_PARAMS=str(params),MPLBACKEND='Agg')
os.chdir(target)
namespace={}
for c in json.loads((root/'GR3_Verify.ipynb').read_text(encoding='utf8'))['cells']:
    if c['cell_type']=='code':
        code=''.join(c['source']).replace('from IPython.display import display, FileLink','display=print; FileLink=str')
        exec(compile(code,'GR3_Verify.ipynb','exec'),namespace)
actual=pd.read_csv(target/'gr3_verification/metrics.csv')
expected=pd.read_csv(root/'study/metrics.csv')
key=['model','policy','seed','period']
assert len(actual)==len(expected)==720
assert not actual.duplicated(key).any()
a,b=[table.set_index(key).sort_index() for table in [actual,expected]]
assert a.index.equals(b.index)
for col in ['n','fraud','accuracy','precision','recall','f1','ap','auc']:
    np.testing.assert_allclose(a[col],b[col],atol=1e-6,equal_nan=True)
print('Verified all 720 rows across 45 model, policy and seed combinations.')
