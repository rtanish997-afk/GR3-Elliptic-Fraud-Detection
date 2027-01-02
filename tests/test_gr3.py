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
import review
import package_results

class SixSeedChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f=review.load()
        cls.s=pd.read_csv(root/'audit/scores.csv').set_index('method')

    def test_exports(self):
        self.assertEqual(review.methods(self.f),sorted(package_results.base+package_results.extra))
        self.assertEqual(len(self.f.columns),4+3*41)
        for name in review.methods(self.f):
            review.validate(self.f,name)

    def test_pairing(self):
        self.assertEqual(review.signflip([1]*6),2/64)
        self.assertEqual(review.signflip([0]*6),1)
        pairs=pd.read_csv(root/'audit/paired.csv')
        self.assertEqual(len(pairs),10)
        np.testing.assert_allclose(pairs.adjusted,np.minimum(1,pairs.p*10))
        self.assertTrue((pairs.adjusted>.05).all())

    def test_refresh_timing(self):
        for policy,n in [('shift25',11),('shift50',8),('shift75',0),('shift90',0)]:
            flag=np.ones(21,bool)
            for name in ['psi','ks']:
                m=pd.read_csv(root/f'study/{name}.csv',index_col=0).values.mean(1)
                flag &= m>np.quantile(m[:6],int(policy[5:])/100)
            self.assertEqual(flag[6:-1].sum(),n)
            last='fixed'
            for k in range(35,50):
                block=self.f[self.f.period==k]
                if k>35 and flag[k-30]:last='every1'
                if last=='fixed' or flag[k-30]:
                    np.testing.assert_allclose(block[policy+'_risk'],block[last+'_risk'])

    def test_ablation_start(self):
        f=self.f.query('period==35')
        for features,init in [(43,'fixed'),(93,'x93fixed'),(187,'x187fixed'),(165,'full165'),(166,'full166')]:
            for policy in ['every1','shift25']:
                np.testing.assert_allclose(f[f'x{features}{policy}_risk'],f[init+'_risk'])
        for policy in ['gnnEvery','gnnShift']:
            np.testing.assert_allclose(f[policy+'_risk'],f.deepGCNDecay_risk)

    def test_delay(self):
        for _,g in self.f.groupby('seed'):
            for delay in [0,2]:
                for k in range(39+delay,50):
                    now=g[g.period==k]
                    hist=g[g.period.between(k-4-delay,k-1-delay)]
                    rate=(1+hist.label.sum())/(2+len(hist))
                    expected=np.quantile(now.fixed_risk,max(0,1-2*rate))
                    np.testing.assert_allclose(now[f'budget{delay}_cutoff'],expected,atol=1e-12)

    def test_attribution(self):
        files=list((root/'audit').glob('importance*.csv'))
        self.assertEqual(len(files),6)
        mean=pd.concat([pd.read_csv(p) for p in files]).groupby('period').mean()
        self.assertEqual(mean.shape,(15,43))
        np.testing.assert_allclose(mean,pd.read_csv(root/'audit/attribution.csv',index_col=0),atol=1e-12)

    def test_graph_search(self):
        for name in ['GCN','SAGE','BWGNN']:
            grid=pd.read_csv(root/f'audit/{name}_search.csv')
            self.assertEqual(len(grid),6)
            self.assertTrue(grid.validationF1.between(0,1).all())
            self.assertTrue(grid.dropout.gt(0).all())

    def test_temporal_checks(self):
        d=pd.read_csv(root/'audit/DGraph_windows.csv')
        self.assertEqual(len(d),24)
        self.assertTrue(d.loc[d['first']==767,'caught'].eq(0).all())
        u=pd.read_csv(root/'audit/trust_scores.csv')
        self.assertEqual(u.groupby('network').seed.nunique().to_dict(),{'Alpha':6,'OTC':6})

if __name__=='__main__':unittest.main()
