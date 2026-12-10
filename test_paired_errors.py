import unittest
from paired_errors import ROOT, load_rows, paired

class PairedTests(unittest.TestCase):
    def test_all_ten_synthetic_rows_accounted_for_once(self):
        rows=load_rows(ROOT/"data"/"synthetic_windows.csv")
        cells=paired(rows)
        self.assertEqual(list(map(len,cells.values())),[5,1,1,3])
        self.assertEqual(cells["only model right"],["test03"])
        self.assertEqual(cells["only rule right"],["test10"])
        self.assertCountEqual(sum(cells.values(),[]),[r["id"] for r in rows if r["split"]=="test"])
