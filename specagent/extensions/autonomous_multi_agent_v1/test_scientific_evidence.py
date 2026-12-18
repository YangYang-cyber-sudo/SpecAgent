import unittest
from unittest.mock import patch
import numpy as np
from .scientific_evidence import explain_plsr,check_contribution

class Preprocessor:
    def _prep(self,X):return np.asarray(X)*2
class Scale:
    mean_=np.array([2.]);scale_=np.array([3.])
    def transform(self,X):return np.asarray(X)-1
class PLS:
    coef_=np.arange(700,dtype=float).reshape(1,-1)/10000
    _x_mean=np.ones(700)*0.1
    intercept_=np.array([.5])
class Model:
    prep=Preprocessor();x_scaler=Scale();y_scaler=Scale();model=PLS()

class EvidenceTest(unittest.TestCase):
    def test_four_independent_targets_and_additivity(self):
        X=np.linspace(0,1,700)[None,:];axis=np.arange(1100.,2500.,2.);m=Model()
        prediction=2+3*.5+float(((X[0]*2-1-.1)*m.model.coef_[0]*3).sum())
        with patch('webapp.auto_analysis.plsr_vip',return_value=np.ones(700)),patch('webapp.auto_analysis.plsr_coefficients',return_value=np.arange(700.)):
            for target in ('protein','oil','moisture','starch'):
                out=explain_plsr(m,X,axis,target,prediction,[(1700,1750),(2200,2250),(2300,2350)])
                self.assertEqual(out['target'],target);self.assertEqual(len(out['vip']),700)
                self.assertEqual(check_contribution(out,prediction,target)['status'],'CHECKED')
                with self.assertRaisesRegex(ValueError,'IDENTITY'):check_contribution(out,prediction,target+'wrong')
    def test_synthetic_fitted_plsr_with_snv_and_exact_prediction(self):
        from webapp.common import boot_engine
        from sklearn.cross_decomposition import PLSRegression
        from sklearn.preprocessing import StandardScaler
        boot_engine()
        from study_runtime.baselines import RegisteredBaselineRegressor
        rng=np.random.default_rng(834);X=rng.uniform(.1,1,(24,700));y=X[:,5]-X[:,27]*.8
        class SNV:
            def _prep(self,a):return (a-a.mean(axis=1,keepdims=True))/a.std(axis=1,ddof=1,keepdims=True)
        m=object.__new__(RegisteredBaselineRegressor);m.axis=np.arange(1100.,2500.,2.);m.candidate={'model':'PLSR','feature':{'kind':'NONE'}};m.prep=SNV()
        prep=m.prep._prep(X);m.x_scaler=StandardScaler().fit(prep);m.y_scaler=StandardScaler().fit(y[:,None]);m.model=PLSRegression(n_components=3,scale=False).fit(m.x_scaler.transform(prep),m.y_scaler.transform(y[:,None]))
        prediction=float(m.predict(X[:1])[0]);o=explain_plsr(m,X[:1],m.axis,'oil',prediction,[(1700,1750)])
        self.assertAlmostEqual(o['reconstructed_prediction'],prediction,places=9)
        self.assertAlmostEqual(float(np.mean(np.asarray(o['vip'])**2)),1.,places=9)
        self.assertEqual(check_contribution(o,prediction,'oil')['status'],'CHECKED')
    def test_chemical_sources_checked_and_unknown_not_invented(self):
        from .scientific_evidence import chemical_candidates,check_chemistry
        c={'target':'protein','status':'SUPPORTED','intervals':[{'lo_nm':1700.,'hi_nm':1750.,'local_contribution':.1,'mean_vip':1.}]}
        h={'bands':[{'lo_nm':1700.,'hi_nm':1750.,'literature':[{'constituent':'oil','reference':{'doi':'test'},'level':'CORN_LITERATURE_ASSOCIATION'}]}]}
        c['chemical_candidates']=chemical_candidates(c,h)
        self.assertEqual(c['chemical_candidates'][0]['classification'],'UNKNOWN')
        self.assertEqual(check_chemistry(c,h)['status'],'CHECKED')
        c['chemical_candidates'][0]['classification']='STRONG_SUPPORT'
        with self.assertRaisesRegex(ValueError,'SOURCE_OR_TARGET'):check_chemistry(c,h)
    def test_synthetic_contribution_figures(self):
        import tempfile
        from pathlib import Path
        from .evidence_preflight import contribution_figures
        c={'axis_nm':list(np.arange(1100.,2500.,2.)),'vip':[1.]*700,'coefficient_standardized_x_and_y':[0.]*700,'local_contributions':[0.]*700}
        with tempfile.TemporaryDirectory() as d:
            contribution_figures(Path(d),'oil',{'contribution':c})
            self.assertEqual(len(list(Path(d).glob('oil_*.pdf'))),3)
            self.assertEqual(len(list(Path(d).glob('oil_*.svg'))),3)
            self.assertEqual(len(list(Path(d).glob('oil_*.png'))),3)
    def test_bad_axis_and_bad_sum_rejected(self):
        X=np.ones((1,700));m=Model()
        with self.assertRaisesRegex(ValueError,'AXIS'):explain_plsr(m,X,np.arange(700),'oil',0,[])
        with patch('webapp.auto_analysis.plsr_vip',return_value=np.ones(700)),patch('webapp.auto_analysis.plsr_coefficients',return_value=np.ones(700)):
            with self.assertRaisesRegex(ValueError,'ADDITIVITY'):explain_plsr(m,X,np.arange(1100.,2500.,2.),'oil',-999,[])

class HistoricalTest(unittest.TestCase):
    def test_metrics_and_duplicate_sample_rejection(self):
        from .history_figures import metrics,validate
        a=[{'sample_id':'a','physical_id':'a','y_true':'1','y_pred':'2'},{'sample_id':'b','physical_id':'b','y_true':'3','y_pred':'2'}]
        self.assertAlmostEqual(metrics(a)['RMSE'],1.)
        self.assertEqual(metrics(a)['bias_pred_minus_true'],0.)
        self.assertEqual(validate(a,2,True),'PRESENT_UNIQUE')
        with self.assertRaisesRegex(ValueError,'DUPLICATE_SAMPLE'):validate(a+[a[0]],3,True)
    def test_physical_identity_missing_is_not_synthesized(self):
        from .history_figures import validate
        a=[{'sample_id':'a'},{'sample_id':'b'}]
        self.assertEqual(validate(a,2,False),'UNVERIFIED_NOT_IN_SOURCE')
        with self.assertRaisesRegex(ValueError,'PHYSICAL_ID'):validate(a,2,True)

if __name__=='__main__':unittest.main()
