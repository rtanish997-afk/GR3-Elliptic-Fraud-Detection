"""Regenerate six-seed predictions outside the repository using a fresh work directory."""
import sys,subprocess,shutil
from pathlib import Path
import pandas as pd
from review import KEY
here=Path(__file__).resolve().parent
root=here.parent
out=Path(sys.argv[1]).resolve()
out.mkdir(parents=True,exist_ok=False)
scripts='schedules combined graph other_graphs full even ablate late deep package_results review'.split()
for script in scripts+['common']:
 shutil.copy2(here/(script+'.py'),out)
def run(name,*args):
 subprocess.run([sys.executable,out/(name+'.py'),*args],check=True,cwd=out)
paths=[root,root/'data/processed/elliptic_preprocessed.npz',root/'data/raw/elliptic_txs_features.csv']
for script in scripts[:5]:run(script,*paths)
run('package_results')
for script in scripts[5:9]:run(script,*paths)
run('package_results','--extra')
for file in ['GR3_predictions.csv.gz','GR3_extensions.csv.gz']:
 def read(folder):return pd.read_csv(folder/file).set_index(KEY).sort_index().sort_index(axis=1)
 pd.testing.assert_frame_equal(read(root),read(out),rtol=1e-5,atol=1e-7)
 print(file,'reproduced')
mean=pd.concat([pd.read_csv(p) for p in out.glob('importance*.csv')]).groupby('period').mean()
mean.to_csv(out/'attribution.csv')
pd.testing.assert_frame_equal(mean,pd.read_csv(here/'attribution.csv',index_col=0),rtol=1e-6,atol=1e-8)
