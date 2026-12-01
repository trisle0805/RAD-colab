import csv
import json
import tempfile
import unittest
from pathlib import Path

from make_csvs import make_csvs
from convert_kb import convert


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.kb = {"classes": ["b", "a"], "propositions": [
            {"id": "P1", "text": "shared", "category": "pleura", "role": "shared", "classes": ["a", "b"], "source_ids": ["S1"]},
            {"id": "P2", "text": "another", "category": "aorta", "role": "characteristic", "classes": ["a"], "source_ids": ["S2"]},
        ]}
        self.write_kb()
        self.csv("excerpts.csv", ["id", "source_excerpt"], [["P1", "quoted"], ["P2", "other quote"]])
        self.csv("folds.csv", ["image_id", "class8", "split_fold0"], [["i1", "a", "train"], ["i2", "b", "val"], ["i3", "a", "test"]])
        self.csv("text.csv", ["image_id", "text"], [["i1", "  text, one  "], ["i2", "second"], ["i3", "third"]])
        (self.root / "sources.md").write_text("- S1: Reference one\n- [S2] Reference two\n", encoding="utf-8")

    def write_kb(self):
        (self.root / "kb.json").write_text(json.dumps(self.kb), encoding="utf-8")

    def csv(self, name, header, rows):
        with (self.root / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)

    def test_csv_order_and_labels(self):
        make_csvs(self.root / "folds.csv", self.root / "text.csv", self.root / "kb.json", 0, self.root / "out", expected_count=3)
        with (self.root / "out/train.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows, [["image", "text", "b", "a"], ["i1.png", "  text, one  ", "0", "1"]])
        self.assertEqual((self.root / "out/ids_train.csv").read_text().splitlines(), ["image_id", "i1"])

    def test_reject_duplicates_missing_text_and_count(self):
        args = (self.root / "folds.csv", self.root / "text.csv", self.root / "kb.json", 0, self.root / "out")
        with self.assertRaisesRegex(ValueError, "expected"):
            make_csvs(*args, expected_count=4)
        self.csv("text.csv", ["image_id", "text"], [["i1", ""], ["i2", "second"], ["i3", "third"]])
        with self.assertRaisesRegex(ValueError, "empty text"):
            make_csvs(*args, expected_count=3)
        self.csv("folds.csv", ["image_id", "class8", "split_fold0"], [["i1", "a", "train"], ["i1", "b", "test"]])
        self.csv("text.csv", ["image_id", "text"], [["i1", "ok"]])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            make_csvs(*args, expected_count=2)

    def test_conversion_shared_and_provenance(self):
        result = convert(self.root / "kb.json", self.root / "excerpts.csv", self.root / "out.json", self.root / "sources.md")
        self.assertEqual([d["disease_id"] for d in result], ["b", "a"])
        self.assertEqual([len(d["propositions"]) for d in result], [1, 2])
        self.assertEqual(result[0]["propositions"][0]["proposition_id"], "b_P1")
        self.assertEqual(result[0]["propositions"][0]["source_category"], "pleura")
        self.assertEqual(result[0]["propositions"][0]["sourceExcerpt"], "quoted")
        self.assertEqual(result[0]["sourceReference"], "S1: Reference one")
        self.assertEqual(result[1]["sourceReference"], "S1: Reference one; S2: Reference two")

    def test_conversion_with_six_column_sources_table(self):
        (self.root / "sources.md").write_text(
            "| ID | Citation | DOI | Year | Publisher | URL |\n"
            "| --- | --- | --- | --- | --- | --- |\n"
            "| S1 | Reference one | 10.1000/one | 2020 | Journal | https://example.org/1 |\n"
            "| S2 | Reference two | 10.1000/two | 2021 | Journal | https://example.org/2 |\n",
            encoding="utf-8",
        )
        args = (self.root / "kb.json", self.root / "excerpts.csv", self.root / "out.json", self.root / "sources.md")
        result = convert(*args)
        self.assertEqual(result[0]["sourceReference"], "S1: Reference one; 10.1000/one")
        self.assertEqual(result[1]["sourceReference"], "S1: Reference one; 10.1000/one; S2: Reference two; 10.1000/two")

    def test_table_sources_override_list_notes(self):
        self.kb["propositions"][0]["source_ids"] = ["S11"]
        self.write_kb()
        (self.root / "sources.md").write_text(
            "- S11: Ghi chú trước bảng\n"
            "| ID | Citation | DOI | Access | Verified | Class |\n"
            "| --- | --- | --- | --- | --- | --- |\n"
            "| S11 | Table reference | DOI 11 | 2024 | yes | a |\n"
            "| S2 | Reference two | DOI 2 | 2024 | yes | a |\n"
            "- S11: Ghi chú sau bảng\n",
            encoding="utf-8",
        )
        args = (self.root / "kb.json", self.root / "excerpts.csv", self.root / "out.json", self.root / "sources.md")
        result = convert(*args)
        self.assertEqual(result[0]["sourceReference"], "S11: Table reference; DOI 11")
        self.assertEqual(result[1]["sourceReference"], "S11: Table reference; DOI 11; S2: Reference two; DOI 2")

    def test_reject_unknown_role_and_missing_excerpt(self):
        self.kb["propositions"][0]["role"] = "unknown"
        self.write_kb()
        args = (self.root / "kb.json", self.root / "excerpts.csv", self.root / "out.json", self.root / "sources.md")
        with self.assertRaisesRegex(ValueError, "unsupported role"):
            convert(*args)
        self.kb["propositions"][0]["role"] = "shared"
        self.write_kb()
        self.csv("excerpts.csv", ["id", "source_excerpt"], [["P1", ""]])
        with self.assertRaisesRegex(ValueError, "excerpt"):
            convert(*args)

    def test_reject_missing_duplicate_and_empty_references(self):
        args = (self.root / "kb.json", self.root / "excerpts.csv", self.root / "out.json", self.root / "sources.md")
        for content, error in [("- S1: Reference one\n", "missing reference for S2"),
                               ("- S1: one\n- S1: two\n", "duplicate source ID"),
                               ("- S1:\n", "empty reference")]:
            with self.subTest(content=content):
                (self.root / "sources.md").write_text(content, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, error):
                    convert(*args)
                self.assertFalse((self.root / "out.json").exists())

    def test_conversion_retains_all_propositions(self):
        args = (self.root / "kb.json", self.root / "excerpts.csv", self.root / "out.json", self.root / "sources.md")
        result = convert(*args)
        self.assertEqual([[p["proposition_id"] for p in d["propositions"]] for d in result],
                         [["b_P1"], ["a_P1", "a_P2"]])

if __name__ == "__main__":
    unittest.main()
