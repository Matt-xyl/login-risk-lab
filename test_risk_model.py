import math
import tempfile
import unittest
from pathlib import Path
from risk_model import *

DATA = Path(__file__).parent / "data/synthetic_windows.csv"


class RiskTests(unittest.TestCase):
    def setUp(self):
        self.rows=load_rows(DATA)
        self.train=[row for row in self.rows if row["split"]=="train"]

    def test_sigmoid_extremes(self):
        self.assertEqual(sigmoid(0),.5)
        self.assertEqual(sigmoid(1000),1)
        self.assertEqual(sigmoid(-1000),0)
        with self.assertRaises(ValueError):
            sigmoid(float("nan"))

    def test_gradient_against_finite_differences(self):
        for w1,w2 in [(0,0),(.3,-.7),(2,1)]:
            loss,g1,g2=loss_gradient(self.train,w1,w2)
            h=1e-5
            a=(loss_gradient(self.train,w1+h,w2)[0]-loss_gradient(self.train,w1-h,w2)[0])/(2*h)
            b=(loss_gradient(self.train,w1,w2+h)[0]-loss_gradient(self.train,w1,w2-h)[0])/(2*h)
            self.assertAlmostEqual(g1,a,places=8)
            self.assertAlmostEqual(g2,b,places=8)

    def test_fit_decreases_loss_and_is_repeatable(self):
        result=fit(self.train)
        self.assertEqual(result,fit(self.train))
        self.assertLess(result[2][-1][1],result[2][0][1])
        self.assertTrue(all(math.isfinite(value) for row in result[2] for value in row))

    def test_confusion_hand_example(self):
        r=confusion([1,1,0,0],[1,0,1,0])
        self.assertEqual([r[k] for k in ("tp","fn","fp","tn")],[1,1,1,1])
        self.assertEqual(r["precision"],.5)
        self.assertEqual(r["recall"],.5)
        self.assertEqual(r["cost"],6)

    def test_undefined_metrics(self):
        r=confusion([0,0],[0,0])
        self.assertIsNone(r["precision"])
        self.assertIsNone(r["recall"])

    def test_threshold_boundary(self):
        row={"failures":10,"accounts":1,"label":1}
        self.assertEqual(evaluate([row],3,0,.5)["tp"],1)

    def test_train_split_is_separate(self):
        ids=[row["id"] for row in self.rows]
        self.assertEqual(len(ids),len(set(ids)))
        self.assertEqual(len(self.train),16)
        self.assertEqual(sum(row["split"]=="validation" for row in self.rows),8)
        self.assertEqual(sum(row["split"]=="test" for row in self.rows),10)

    def test_csv_rejects_bad_data(self):
        header="id,split,failures,accounts,label\n"
        for body in ["", "a,train,-1,1,0\n", "a,train,2,3,1\n",
                     "a,train,2,1,2\n", "a,train,nan,1,0\n",
                     "a,train,1,1,0\na,test,1,1,0\n",
                     "a,unknown,1,1,0\n", "a,train,2,0,0\n",
                     "a,train,1,1,0,extra\n"]:
            with tempfile.TemporaryDirectory() as folder:
                path=Path(folder)/"bad.csv"
                path.write_text(header+body)
                with self.assertRaises(ValueError):
                    load_rows(path)

    def test_invalid_parameters(self):
        for action in [lambda:fit([]), lambda:fit(self.train,steps=0),
                       lambda:fit(self.train,learning_rate=0),
                       lambda:loss_gradient(self.train,0,0,-1),
                       lambda:evaluate(self.train,0,0,1.1),
                       lambda:confusion([],[])]:
            with self.assertRaises(ValueError):
                action()


if __name__ == "__main__":
    unittest.main()
