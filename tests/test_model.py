import unittest
import numpy as np
from schurfuse import SchurFuse
from schurfuse.core import fit_geometry, global_score, metrics

class ModelTest(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(4)
        self.y=rng.choice([-1.,1.],80)
        self.o=self.y[:,None]*np.array([.8,.2,.4,.9])+rng.normal(size=(80,4))
        self.model=SchurFuse()
        self.model.geometry_=fit_geometry(self.o,self.y)
        self.model.calibration_=np.array([.2,-.1])

    def test_conditional_identity_all_subsets(self):
        for mask in range(16):
            subset=tuple(j for j in range(4) if mask&(1<<j))
            before,J=self.model.state(self.o,subset)
            for added in range(4):
                if added in subset:continue
                update=self.model.innovation(self.o,subset,added)
                after,JJ=self.model.state(self.o,subset+(added,))
                np.testing.assert_allclose(before+update["correction"],after,atol=1e-12)
                self.assertAlmostEqual(J+update["precision_increment"],JJ)

    def test_full_score(self):
        raw,_=self.model.state(self.o)
        np.testing.assert_allclose(raw,global_score(self.o,self.model.geometry_))

    def test_metric_boundaries(self):
        y=np.array([-1.,0.,1.]);p=np.array([-.5,0.,.5])
        self.assertEqual(metrics(y,p,"sims")["Acc2"],1.)
        self.assertEqual(metrics(y,p,"mustardpp")["Acc2"],1.)

    def test_fit_predict(self):
        rng=np.random.default_rng(8)
        record={k:rng.normal(size=(36,5)) for k in ("text","audio","vision")}
        record["target"]=np.tile([-1.,1.],18)
        model=SchurFuse(seed=7).fit(record)
        result=model.predict(record)
        self.assertEqual(result.shape,(36,))
        self.assertTrue(np.isfinite(result).all())
        self.assertTrue(np.all(np.abs(result)<=1))

if __name__=="__main__":
    unittest.main()
