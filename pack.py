"""Build a portable, inference-only input from the committed checkpoints.
Run from the repository root. No original transactions or node labels are packed.
"""
from pathlib import Path
import json, sys
import torch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
weights = ROOT / 'checkpoints'
out = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT / 'GR3_parameters.npz'
pack = {}
for result in sorted(weights.glob('*/result.json')):
    model = result.parent.name
    pack[model+'_cut'] = float(json.loads(result.read_text())['threshold'])
    if model.startswith('XGBoost'):
        pack[model] = np.fromfile(result.with_name('final.ubj'),dtype='u1')
    else:
        params = torch.load(result.with_name('final.pt'), map_location='cpu', weights_only=True)
        for key, value in params.items():
            pack[model+'_'+key] = value.numpy()
events = pd.read_csv(ROOT/'study/drift_results.csv')
policies = sorted(events.policy.unique())
pack['policies'] = np.array(policies)
for row in events[events['update']].itertuples():
    name = f'{row.policy}_{row.seed}'
    key = name+'_'+str(row.period)
    pack[key] = np.fromfile(weights/name/f'after_{row.period}.ubj', dtype='u1')
    pack[key+'_drop'] = np.array(json.loads(row.removed_next),dtype=int)
reference = pd.read_csv(ROOT/'study/metrics.csv')
pack['metric_csv'] = np.array(reference.query('period==0').to_csv(index=False))
np.savez_compressed(out,**pack)
print(out.name, out.stat().st_size, 'bytes,',len(pack),'arrays')
