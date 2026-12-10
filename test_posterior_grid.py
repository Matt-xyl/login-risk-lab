import math
import unittest
from posterior_grid import integrate
from risk_model import sigmoid

class GridTests(unittest.TestCase):
    def test_no_feature_signal_recovers_symmetric_truncated_prior(self):
        g=integrate([{"failures":0,"accounts":0,"label":0}],2,5,39)
        self.assertAlmostEqual(sum(w for _,_,w in g.atoms),1.,places=13)
        for mean in g.mean:self.assertAlmostEqual(mean,0.,places=12)
        self.assertAlmostEqual(g.predictive(0,0),1/(1+math.exp(3)),places=13)
    def test_independent_midpoint_quadrature_nonidentifiable_design(self):
        rows=[{"failures":10,"accounts":5,"label":1},{"failures":10,"accounts":5,"label":0}]
        g=integrate(rows,1.5,5,61)
        # Identical columns: only a+b appears in the likelihood. Symmetric priors
        # imply equal marginal means, not separate identification by the observations.
        self.assertAlmostEqual(*g.mean,places=12)
        m=105; mass=prediction=first=0.
        for i in range(m):
            a=-5+(i+.5)*10/m
            for j in range(m):
                b=-5+(j+.5)*10/m
                p=1/(1+math.exp(3-a-b))
                w=math.exp(-(a*a+b*b)/(2*1.5**2))*p*(1-p)
                mass+=w;prediction+=w/(1+math.exp(3-a-.6*b));first+=w*a
        self.assertAlmostEqual(g.predictive(1,.6),prediction/mass,delta=.0001)
        self.assertAlmostEqual(g.mean[0],first/mass,delta=.0003)
    def test_bounds_and_prior_matter(self):
        rows=[{"failures":10,"accounts":5,"label":1}]*5
        a=integrate(rows,.5,6,51); b=integrate(rows,2,6,51)
        self.assertGreater(b.predictive(1,1)-a.predictive(1,1),.2)
        self.assertGreater(integrate(rows,2,1,41).edge_mass,b.edge_mass)
    def test_bad_settings(self):
        for args in ((0,4,31),(2,0,31),(2,4,2),(2,4,1e6)):
            with self.assertRaises(ValueError):integrate([], *args)
