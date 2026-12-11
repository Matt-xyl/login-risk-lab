"""Tests for the public figure's accounting, rendering and accessibility."""
import unittest
from xml.etree import ElementTree as ET

import render_window_comparison as g
from paired_errors import paired
from risk_model import load_rows


class PublicComparison(unittest.TestCase):
    def test_eight_possible_label_model_rule_triples(self):
        rows=[dict(id=str(i),label=str(t),model_alert=str(m),baseline_alert=str(r))
              for i,(t,m,r) in enumerate((t,m,r) for t in (0,1) for m in (0,1) for r in (0,1))]
        cells, matrices=g.summarize(rows)
        self.assertEqual(cells,{k:[1,1] for k in g.CELLS})
        self.assertEqual(matrices,[dict(tp=2,fp=2,tn=2,fn=2)]*2)

    def test_record_order_has_no_effect(self):
        import csv
        with g.PREDICTIONS.open(encoding="utf-8", newline="") as f: rows=list(csv.DictReader(f))
        self.assertEqual(g.summarize(rows),g.summarize(reversed(rows)))

    def test_duplicate_invalid_and_empty_records_refused(self):
        base=dict(id="fixture",label="0",model_alert="0",baseline_alert="0")
        for bad in ([],[base,base],[dict(base,id="")],[dict(base,label="not reviewed")],
                    [dict(base,model_alert="")],[dict(base,baseline_alert="2")]):
            with self.subTest(bad=bad),self.assertRaises(ValueError): g.summarize(bad)

    def test_pinned_paired_cells_and_confusion_matrices(self):
        cells, matrices=g.read_result()
        self.assertEqual(cells,{"both_right":[2,3],"model_only":[1,0],"rule_only":[1,0],"both_wrong":[1,2]})
        self.assertEqual(matrices,[dict(tp=3,fp=2,tn=3,fn=2)]*2)
        rerun=paired(load_rows(g.ROOT/"data"/"synthetic_windows.csv"))
        keys=("both right","only model right","only rule right","both wrong")
        self.assertEqual([sum(cells[k]) for k in g.CELLS],[len(rerun[k]) for k in keys])

    def test_label_counts_in_each_cell_against_refitted_fixture(self):
        rows = load_rows(g.ROOT / "data" / "synthetic_windows.csv")
        labels = {row["id"]: row["label"] for row in rows if row["split"] == "test"}
        refitted = paired(rows)
        self.assertEqual(
            sorted(name for ids in refitted.values() for name in ids), sorted(labels)
        )
        cells, _ = g.read_result()
        outcomes = ("both right", "only model right", "only rule right", "both wrong")
        for cell, outcome in zip(g.CELLS, outcomes):
            observed = [labels[name] for name in refitted[outcome]]
            self.assertEqual(cells[cell], [observed.count(0), observed.count(1)])

    def test_readme_table_gives_the_same_four_outcomes_and_totals(self):
        cells, _ = g.read_result()
        readme = (g.ROOT / "README.md").read_text(encoding="utf-8")
        labels = ("Both right", "Only the fitted model right",
                  "Only the simple rule right", "Both wrong")
        for key, label in zip(g.CELLS, labels):
            no, yes = cells[key]
            self.assertIn(f"| {label} | {yes} | {no} | {yes + no} |", readme)
        yes = sum(pair[1] for pair in cells.values())
        no = sum(pair[0] for pair in cells.values())
        self.assertIn(f"| Total | {yes} | {no} | {yes + no} |", readme)

    def test_svg_has_ten_marks_and_matches_exact_group_label_counts(self):
        cells,matrices=g.read_result()
        svg=ET.fromstring(g.draw(cells,matrices))
        ns={"s":"http://www.w3.org/2000/svg"}
        marks=svg.findall(".//s:circle[@data-window]",ns)
        self.assertEqual(len(marks),10)
        groups=svg.findall(".//s:g[@data-cell]",ns)
        self.assertEqual(len(groups),4)
        for cell in groups:
            k=cell.attrib["data-cell"]
            dots=cell.findall("s:circle[@data-window]",ns)
            filled=sum(d.attrib["fill"]=="#165e66" for d in dots)
            self.assertEqual([len(dots)-filled,filled],cells[k])
        self.assertIsNotNone(svg.find("s:title",ns))
        self.assertIn("fictional",svg.find("s:desc",ns).text)
        self.assertEqual(svg.attrib["aria-labelledby"],"title description")
        self.assertEqual(g.draw(cells, matrices),g.FIGURE.read_bytes())

    def test_no_record_ids_or_external_assets_in_standalone_svg(self):
        raw=g.FIGURE.read_bytes().decode()
        self.assertNotIn("test01",raw)
        self.assertNotIn("<script",raw)
        self.assertNotIn("href=",raw)
        self.assertNotIn("<image",raw)
        self.assertEqual(set(ET.fromstring(raw).attrib)&{"onload","onclick"},set())

    def test_new_distribution_requires_new_layout_review(self):
        with self.assertRaises(ValueError):
            g.draw({k:([10,0] if k=="both_right" else [0,0]) for k in g.CELLS},[dict(tp=0,tn=10)]*2)
