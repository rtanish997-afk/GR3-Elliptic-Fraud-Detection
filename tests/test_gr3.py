"""Run with python -m unittest discover -s tests -v after installing requirements."""
import sys,unittest
from pathlib import Path
import numpy as np
import pandas as pd
import torch
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root),str(root/'audit')]
from score import metrics
from bwgnn import bank
from dgraph import prepare
from src.fit_transforms import fit
from src.supervised import known_mask

class ProjectChecks(unittest.TestCase):
    def test_unknown_and_future(self):
        np.testing.assert_array_equal(known_mask([1,0,-1],[1,1,1]),[True,True,False])
        a=np.array([[1.,2.],[2.,3.],[4.,5.]])
        t=np.array([27,28,29]); ref=fit(a,t,28)
        a[2,:]=1e9
        for k,v in fit(a,t,28).items():np.testing.assert_array_equal(v,ref[k])
    def test_beta_basis(self):
        for lam in (0.,.5,1.,1.5,2.):
            x=lam/2
            actual=bank(torch.ones((1,1)),torch.tensor([[1.-lam]]).to_sparse())
            torch.testing.assert_close(actual,torch.tensor([[3*(1-x)**2,6*x*(1-x),3*x*x]]))
    def test_pr_conventions(self):
        r=metrics(pd.DataFrame({'label':[1,0,1],'pred':[1,1,0],'risk':[.9,.6,.3]}))
        self.assertAlmostEqual(r['ap'],5/6)
        self.assertAlmostEqual(r['pr_auc'],19/24)
        self.assertAlmostEqual(r['f1'],.5)
        self.assertTrue(np.isnan(metrics(pd.DataFrame({'label':[0],'pred':[0],'risk':[.1]}))['f1']))
    def test_all_seeds_and_minima(self):
        s=pd.read_csv(root/'results/seeds.csv')
        a=pd.read_csv(root/'results/periods.csv')
        self.assertEqual((len(s),len(a)),(48,720))
        for r in s.itertuples():
            z=a[(a.model==r.model)&(a.policy==r.policy)&(a.seed==r.seed)]
            self.assertEqual(set(z.period),set(range(35,50)))
            self.assertEqual((z.n.sum(),z.fraud.sum()),(16670,1083))
            self.assertEqual(r.refits,z['update'].sum())
            self.assertAlmostEqual(r.f1,2*z.tp.sum()/(z.fraud.sum()+z.alerts.sum()))
            self.assertEqual(str(r.worst_periods),'|'.join(map(str,z.loc[z.f1==z.f1.min(),'period'])))
    def test_refits(self):
        a=pd.read_csv(root/'results/periods.csv')
        b=a[a['update']]
        self.assertTrue((b.period<49).all())
        self.assertEqual(len(b[b.policy=='every']),42)
        self.assertEqual(b[b.policy=='combined'][['seed','period']].values.tolist(),[[42,38]])
        self.assertFalse(a.drift.any())
        for r in b.itertuples():
            self.assertTrue((root/f'checkpoints/{r.policy}_{r.seed}/after_{r.period}.ubj').exists())
    def test_dgraph_time_order(self):
        a=pd.DataFrame(dict(u=[1,2,2,3,1],i=[4,4,5,5,4],ts=[1,1,1,2,3],label=[1,0,0,1,1]))
        z=prepare(a)
        self.assertEqual(z.loc[2,'prior_max'],0)
        self.assertEqual(z.loc[3,'prior_max'],1)
        pd.testing.assert_frame_equal(z.loc[[1,2]],prepare(a.iloc[:3]))
    def test_private_rows_absent_from_dashboard(self):
        page=(root/'dashboard/GR3_Dashboard.html').read_text(encoding='utf8')
        self.assertNotIn('node_id',page)
        self.assertNotIn('/*periods*/',page)
        self.assertIn('Full BWGNN',page)
if __name__=='__main__':unittest.main()
