import unittest
from fractions import Fraction as F
from decision_costs import at,average_precision,choose,curve

class CostTests(unittest.TestCase):
    def test_hand_computed_tied_scores(self):
        rows=[(.8,1),(.8,0),(.3,1),(.1,0)]
        pts=curve(rows)
        self.assertEqual(pts,[(None,0,0,2,2),(.8,1,1,1,1),(.3,2,1,1,0),(.1,2,2,0,0)])
        self.assertEqual(average_precision(pts),F(7,12))
        self.assertEqual(choose(rows,1,5),.3)
        self.assertIsNone(choose(rows,5,1))
    def test_degenerate_labels_and_constant_scores(self):
        self.assertIsNone(average_precision(curve([(.5,0),(.5,0)])))
        self.assertEqual(average_precision(curve([(.5,1),(.5,1)])),1)
        self.assertEqual(average_precision(curve([(.5,0),(.5,1)])),F(1,2))
    def test_train_and_threshold_do_not_see_test_labels(self):
        validation=[(.8,1),(.7,0),(.3,1),(.1,0)]
        cut=choose(validation,1,1)
        self.assertNotEqual(at([(.95,1),(.05,0)],cut),at([(.95,0),(.05,1)],cut))
        self.assertEqual(cut,choose(validation[::-1],1,1))
    def test_invalid_input(self):
        for bad in ([],[(float("nan"),1)],[(2,0)],[(.3,5)]):
            with self.assertRaises(ValueError): curve(bad)
        with self.assertRaises(ValueError):choose([(.4,1)],0,1)
