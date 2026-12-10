import math
import unittest
from posterior_grid import integrate

class DomainTests(unittest.TestCase):
    def test_unresolved_or_underflowing_prior_is_refused(self):
        for prior,bound,n in ((1e-160,8,4),(1e-170,8,4),(.05,8,4),(2.,1e-200,10)):
            with self.subTest(prior=prior,bound=bound,n=n),self.assertRaises(ValueError):
                integrate([],prior,bound,n)
    def test_finite_normalization_on_even_and_odd_grids_at_supported_limits(self):
        rows=[{"failures":10000,"accounts":10000,"label":1},{"failures":0,"accounts":0,"label":0}]
        for sd,b,n in ((.05,.05,4),(.05,.05,5),(50,50,4),(50,50,5),(1,8,17),(2.,8.,22)):
            for sample in ([],rows):
                g=integrate(sample,sd,b,n)
                self.assertAlmostEqual(math.fsum(w for a,b,w in g.atoms),1.,places=13)
                self.assertTrue(all(math.isfinite(v) for atom in g.atoms for v in atom))
                self.assertTrue(all(math.isfinite(m) for m in g.mean))
                self.assertTrue(0<=g.predictive(1,.6)<=1)
