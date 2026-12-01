"""Convert MIMIC propositions to P1's disease-oriented KB schema.

Markdown references use entries such as ``- S01: citation`` or ``- [S01] citation``,
or six-column tables with the source ID in the first column.
"""
import argparse
import csv
import json
from pathlib import Path
import re
import sys


def read_sources(path):
    sources = {}
    current = None
    pattern = re.compile(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)?(?:\*\*)?(?:\[(S\d+)\]|(S\d+))(?:\*\*)?\s*(?::|[-–—.]|\s)\s*(.*)$", re.IGNORECASE)
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    table_sources = {}
    for line in lines:
        if line.strip().startswith("|"):
            # Split on unescaped pipes, preserving literal pipes inside cells.
            cells = re.split(r"(?<!\\)\|", line.strip().strip("|"))
            cells = [cell.strip().replace(r"\|", "|") for cell in cells]
            source_match = re.fullmatch(r"(?:\*\*)?\[?(S\d+)\]?(?:\*\*)?", cells[0], re.IGNORECASE)
            if len(cells) == 6 and source_match:
                source_id = source_match.group(1)
                if source_id in table_sources:
                    raise ValueError(f"duplicate source ID: {source_id}")
                table_sources[source_id] = "; ".join(cell for cell in cells[1:3] if cell)
    if table_sources:
        if any(not value.strip() for value in table_sources.values()):
            raise ValueError("sources Markdown contains an empty reference")
        return table_sources
    for line in lines:
        if line.strip().startswith("|"):
            current = None
            continue
        match = pattern.match(line)
        if match:
            source_id = match.group(1) or match.group(2)
            if source_id in sources:
                raise ValueError(f"duplicate source ID: {source_id}")
            sources[source_id] = match.group(3).strip()
            current = source_id
        elif current and line.strip() and not line.lstrip().startswith("#"):
            sources[current] += " " + line.strip()
        elif not line.strip() or line.lstrip().startswith("#"):
            current = None
    if not sources:
        raise ValueError("sources Markdown contains no source entries")
    if any(not value.strip() for value in sources.values()):
        raise ValueError("sources Markdown contains an empty reference")
    return sources


def convert(kb_path, excerpts_path, output_path, sources_path):
    with Path(kb_path).open(encoding="utf-8") as handle:
        kb = json.load(handle)
    classes = kb["classes"]
    if not isinstance(classes, list) or not classes or any(not isinstance(c, str) or not c for c in classes) or len(set(classes)) != len(classes):
        raise ValueError("classes must be unique non-empty strings")
    with Path(excerpts_path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"id", "source_excerpt"}.issubset(reader.fieldnames or []):
            raise ValueError("excerpts CSV requires id and source_excerpt")
        excerpts = {}
        for row in reader:
            if not row["id"] or row["id"] in excerpts:
                raise ValueError(f"duplicate or empty excerpt ID: {row['id']!r}")
            excerpts[row["id"]] = row["source_excerpt"]
    sources = read_sources(sources_path)
    entries = {name: [] for name in classes}
    refs = {name: set() for name in classes}
    seen = set()
    for prop in kb["propositions"]:
        pid = prop["id"]
        if not isinstance(pid, str) or not pid or pid in seen:
            raise ValueError(f"duplicate or invalid proposition ID: {pid!r}")
        seen.add(pid)
        if prop.get("role") not in {"characteristic", "shared"}:
            raise ValueError(f"unsupported role for {pid}: {prop.get('role')!r}")
        text, category = prop.get("text"), prop.get("category")
        excerpt = excerpts.get(pid)
        if not isinstance(text, str) or not text.strip() or not isinstance(category, str) or not category.strip() or not excerpt or not excerpt.strip():
            raise ValueError(f"missing text, category, or source excerpt for {pid}")
        owners, ids = prop.get("classes"), prop.get("source_ids")
        if not isinstance(owners, list) or not owners or len(set(owners)) != len(owners) or any(c not in entries for c in owners):
            raise ValueError(f"invalid classes for {pid}")
        if not isinstance(ids, list) or not ids or any(not isinstance(s, str) or not s.strip() for s in ids):
            raise ValueError(f"missing source IDs for {pid}")
        for source_id in ids:
            if source_id not in sources:
                raise ValueError(f"missing reference for {source_id}")
        for owner in owners:
            entries[owner].append({"proposition_id": f"{owner}_{pid}", "category": "morphology", "source_category": category, "canonicalDescription": text, "polarity": 1, "sourceExcerpt": excerpt, "source_ids": ids})
            refs[owner].update(ids)
    result = []
    for owner in classes:
        if not entries[owner]:
            raise ValueError(f"class has no propositions: {owner}")
        reference = "; ".join(f"{sid}: {sources[sid]}" for sid in sorted(refs[owner]))
        result.append({"disease_id": owner, "sourceReference": reference, "propositions": entries[owner]})
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kb-json", required=True)
    parser.add_argument("--propositions-csv", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--sources-md", required=True, help="Markdown source ID references")
    parser.add_argument("--bert-dir", help="ClinicalBERT tokenizer directory for token-length report")
    args = parser.parse_args()
    result = convert(args.kb_json, args.propositions_csv, args.out, args.sources_md)
    # Use the actual P1 loader; the project root is needed when invoked as a script.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from proposition.data.knowledge_base import load_proposition_kb
    kb = load_proposition_kb(args.out, [d["disease_id"] for d in result])
    print(f"Diseases: {kb.num_diseases}; records per disease: {kb.disease_prop_counts.tolist()}; unique query texts: {len(kb.unique_texts)}")
    if args.bert_dir:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.bert_dir, local_files_only=True)
        print(f"Maximum query tokens (including special tokens): {max(len(tokenizer.encode(t, truncation=False)) for t in kb.unique_texts)}")
    else:
        print("Maximum query tokens: not measured (supply --bert-dir)")


if __name__ == "__main__":
    main()
