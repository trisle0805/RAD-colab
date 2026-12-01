# MIMIC9 curated proposition KB

`kb_propositions.json` is derived from the user-provided `documents/mimic_kb_9class.json` and `documents/propositions_9class.csv`, excluding proposition IDs P067 and P069. It contains 77 distinct source propositions; shared propositions are expanded per disease. The source files and their manifest are not modified. Original source categories and IDs are retained as extra fields.

The supplied KB names `sources_9class.md`, but that reference file was not supplied. The existing asset contains **unresolved** source IDs and should not be used as a validated KB. The configuration leaves `kb_path` blank until a replacement is generated. Excerpts are reproduced from the supplied CSV, not independently verified.

Generate with `scripts/mimic9/convert_kb.py`, specifying the KB JSON, excerpts CSV, reference Markdown via required `--sources-md`, output file, and `--exclude-id P067 --exclude-id P069`. Markdown references must use entries such as `- S01: citation` or `- [S01] citation`; each used source ID must have a non-empty reference. Use `--bert-dir` pointing to a local ClinicalBERT tokenizer to report maximum query token length. The conversion CLI validates output with the P1 loader and thus requires the project's PyTorch dependencies.

No patient folds, reports, or images are included in this directory.
