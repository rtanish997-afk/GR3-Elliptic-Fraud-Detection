"""Snapshot-level threshold adaptation. No training on late-period labels."""
from common import *
data=pd.read_csv(R/'GR3_predictions.csv.gz')
for s in seeds:
 f=data[data.seed==s]
 assert np.array_equal(f.tx_id,ids[q])
 z=f.fixed_risk.to_numpy()
 for delay in (0,2):
  c=f.fixed_cutoff.to_numpy().copy()
  for k in range(39+delay,50):
   hist=(t[q]>=k-4-delay)&(t[q]<k-delay)
   now=t[q]==k
   assert t[q][hist].max()==k-1-delay
   # Budget two alerts per estimated positive, scaled to this snapshot.
   rate=(1+y[q][hist].sum())/(2+hist.sum())
   c[now]=np.quantile(z[now],1-min(1,2*rate))
  save('budget'+str(delay),s,z,c)
