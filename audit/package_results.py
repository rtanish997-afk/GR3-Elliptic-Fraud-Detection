"""Run in a fresh working folder with per-seed exports. Use --extra after the second stage."""
import sys
from pathlib import Path
import pandas as pd
from review import validate,COST
base='BetaMLP GCNtuned GCNweighted SAGE combined every1 every2 every3 every5 fixed full165 full166 rolling shift25 shift50 shift75 shift90 weighted'.split()
extra='even8 even11 budget0 budget2 decay deepGCN deepGCNDecay gnnEvery gnnShift deepSAGE deepBWGNN x93fixed x187fixed'.split()+[f'x{n}{m}' for n in (43,93,187,165,166) for m in ('every1','shift25')]
if __name__=='__main__':
 root=Path(sys.argv[1]) if len(sys.argv)>1 and sys.argv[1]!='--extra' else Path(__file__).parent
 more='--extra' in sys.argv
 parts=[]
 for s in [42,123,2026,7,314,999]:
  result=None
  for name in sorted(extra if more else base):
   z=pd.read_csv(root/f'{name}-{s}.csv.gz',float_precision='round_trip')
   assert z.refits.eq(COST.get(name,int(name=='combined' and s==42))).all(),name
   keys=z[['tx_id','period','label']]
   if result is None:result=keys.assign(seed=s)
   assert keys.equals(result[keys.columns])
   for field,src in [('risk','risk'),('pred','pred'),('cutoff','threshold')]:
    result[name+'_'+field]=z[src]
   validate(result,name)
  parts.append(result)
 f=pd.concat(parts)
 assert len(f)==100020 and not f.duplicated(['seed','tx_id']).any()
 file=root/('GR3_extensions.csv.gz' if more else 'GR3_predictions.csv.gz')
 f.to_csv(file,index=False,compression={'method':'gzip','compresslevel':3,'mtime':0})
 print(file,f.shape)
