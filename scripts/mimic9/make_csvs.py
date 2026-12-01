"""Create deterministic P1 CSVs from the existing patient-grouped folds."""
import argparse
import csv
import json
from pathlib import Path


def read_rows(path, required):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not set(required).issubset(reader.fieldnames):
            raise ValueError(f"{path}: missing columns {set(required) - set(reader.fieldnames or [])}")
        return list(reader)


def make_csvs(folds_csv, text_csv, kb_json, fold, out_dir, expected_count=10493):
    with Path(kb_json).open(encoding="utf-8") as handle:
        classes = json.load(handle)["classes"]
    if not isinstance(classes, list) or not classes or any(not isinstance(c, str) or not c for c in classes) or len(set(classes)) != len(classes):
        raise ValueError("KB classes must be unique non-empty strings")
    if fold not in range(5):
        raise ValueError("fold must be between 0 and 4")
    split_column = f"split_fold{fold}"
    folds = read_rows(folds_csv, ("image_id", "class8", split_column))
    texts = read_rows(text_csv, ("image_id", "text"))
    text_by_id = {}
    for row in texts:
        image_id = row["image_id"]
        if not image_id or image_id in text_by_id:
            raise ValueError(f"duplicate or empty text image_id: {image_id!r}")
        text_by_id[image_id] = row["text"]
    result = {name: [] for name in ("train", "val", "test")}
    seen = set()
    for row in folds:
        image_id, label, split = row["image_id"], row["class8"], row[split_column]
        if not image_id or image_id in seen or Path(image_id).name != image_id or '/' in image_id or '\\' in image_id:
            raise ValueError(f"invalid or duplicate image_id: {image_id!r}")
        seen.add(image_id)
        if split not in result or label not in classes:
            raise ValueError(f"invalid split or class for {image_id}")
        text = text_by_id.get(image_id)
        if text is None or not text.strip():
            raise ValueError(f"missing or empty text for {image_id}")
        one_hot = [int(label == name) for name in classes]
        if sum(one_hot) != 1:
            raise ValueError(f"invalid one-hot label for {image_id}")
        result[split].append((image_id, text, one_hot))
    if len(seen) != expected_count:
        raise ValueError(f"expected {expected_count} images, found {len(seen)}")
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    for split, rows in result.items():
        with (output / f"{split}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image", "text", *classes])
            writer.writerows([[f"{image_id}.png", text, *labels] for image_id, text, labels in rows])
        with (output / f"ids_{split}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image_id"])
            writer.writerows([[image_id] for image_id, _, _ in rows])
    return {split: len(rows) for split, rows in result.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds-csv", required=True)
    parser.add_argument("--text-csv", required=True)
    parser.add_argument("--kb-json", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    print(make_csvs(args.folds_csv, args.text_csv, args.kb_json, args.fold, args.out_dir))


if __name__ == "__main__":
    main()
