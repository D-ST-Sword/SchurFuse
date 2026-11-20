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

    def test_source_query(self):
        rank=self.model.rank_sources(existing=(3,))
        self.assertEqual({j for j,_ in rank},{0,1,2})
        self.assertEqual([v for _,v in rank],sorted([v for _,v in rank],reverse=True))
        q=self.model.query(self.o,existing=(3,),added=rank[0][0])
        np.testing.assert_allclose(q["state_after"]-q["state_before"],q["correction"],atol=1e-12)
        self.assertAlmostEqual(q["information"],rank[0][1])
        with self.assertRaises(ValueError):
            self.model.rank_sources(existing=(3,),candidates=(3,))
        with self.assertRaises(ValueError):
            self.model.rank_sources(candidates=(0,0))

    def test_coordinate_invariance(self):
        d=np.array([-2.,.4,3.,-.7]);c=np.array([.2,2.,-1.,.3])
        g=self.model.geometry_
        other=SchurFuse()
        other.geometry_={"offset":d*g["offset"]+c,"h":d*g["h"],
                         "covariance":d[:,None]*g["covariance"]*d[None,:]}
        other.calibration_=self.model.calibration_.copy()
        for mask in range(16):
            ix=tuple(j for j in range(4) if mask&(1<<j))
            np.testing.assert_allclose(self.model.state(self.o,ix)[0],
                                       other.state(self.o*d+c,ix)[0],atol=1e-12)
            for j in range(4):
                if j in ix:continue
                a=self.model.query(self.o,ix,j);b=other.query(self.o*d+c,ix,j)
                self.assertAlmostEqual(a["information"],b["information"])
                np.testing.assert_allclose(a["correction"],b["correction"],atol=1e-12)

    def test_query_matches_direct_subset_prediction(self):
        for existing, added in [((),0), ((3,),2), ((0,3),1), ((0,1,3),2)]:
            q=self.model.query(self.o,existing,added)
            np.testing.assert_allclose(q['prediction_before'],self.model.predict_scores(self.o,existing))
            np.testing.assert_allclose(q['prediction_after'],self.model.predict_scores(self.o,existing+(added,)))

    def test_source_ranking_boundaries_and_ties(self):
        self.assertEqual(self.model.rank_sources(existing=(0,1,2,3)),[])
        self.assertEqual(self.model.rank_sources(candidates=()),[])
        self.assertEqual([j for j,_ in self.model.rank_sources(candidates=(2,))],[2])
        for existing,candidates in [((3,3),(0,)), ((4,),(0,)), ((3,),(4,)), ((3,),(-1,))]:
            with self.assertRaises(ValueError):
                self.model.rank_sources(existing,candidates)
        self.model.geometry_={'offset':np.zeros(4),'h':np.ones(4),'covariance':np.eye(4)}
        self.assertEqual([j for j,_ in self.model.rank_sources(candidates=(2,0,1))],[0,1,2])

    def test_original_mustard_uses_same_binary_estimator(self):
        rng=np.random.default_rng(8)
        record={k:rng.normal(size=(36,5)) for k in ('text','audio','vision')}
        record['target']=np.tile([-1.,1.],18)
        original=SchurFuse('mustard',seed=7).fit(record)
        extended=SchurFuse('mustardpp',seed=7).fit(record)
        self.assertEqual(original.dataset,'mustard')
        np.testing.assert_allclose(original.predict(record),extended.predict(record),atol=1e-12)
        self.assertEqual(metrics(self.y,self.o[:,0],'mustard'),metrics(self.y,self.o[:,0],'mustardpp'))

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
