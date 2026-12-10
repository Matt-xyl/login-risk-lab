import csv
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from paired_errors import ROOT


class CostCliTests(unittest.TestCase):
    def test_no_positive_holdout_keeps_three_cost_comparisons(self):
        with TemporaryDirectory() as td:
            root=Path(td)
            for f in ("risk_model.py","paired_errors.py","decision_costs.py"):
                shutil.copyfile(ROOT/f,root/f)
            (root/"data").mkdir()
            path=root/"data"/"synthetic_windows.csv"
            with (ROOT/"data"/path.name).open(encoding="utf8",newline="") as f:
                r=csv.DictReader(f); fields=r.fieldnames;rows=list(r)
            for r in rows:
                if r["split"]=="test":r["label"]="0"
            with path.open("w",encoding="utf8",newline="") as f:
                w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
            p=subprocess.run([sys.executable,"decision_costs.py"],cwd=root,text=True,capture_output=True)
            self.assertEqual(p.returncode,0,p.stderr)
            self.assertIn("unavailable (no held-out positives)",p.stdout)
            self.assertIn("prevalence: 0.00",p.stdout)
            after=p.stdout.split("fixed rule cost",1)[1].strip().splitlines()
            self.assertEqual(len(after),3)
