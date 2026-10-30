"""Single-label SkinCAP source adapter for K34 Open Baseline training."""

from __future__ import annotations

import csv
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from torch.utils.data import Dataset

from proposition.data.caption_masking import DEFAULT_MASK_TOKEN, DiseaseAliasMasker


class OpenSkinCAPDataset(Dataset):
    """Load masked SkinCAP cases and validate deterministic single-label targets.

    Class order is defined by the training CSV label-column header order. Pass
    that order to validation/test datasets to reject incompatible split files.
    """

    def __init__(
        self,
        csv_path: str | Path,
        *,
        disease_aliases: Mapping[str, Iterable[str]] | Iterable[str],
        image_root: str | Path | None = None,
        transform: Callable[[Any], Any] | None = None,
        class_order: Sequence[str] | None = None,
        case_id_column: str | None = None,
        image_column: str | None = None,
        caption_column: str | None = None,
        label_columns: Sequence[str] | None = None,
        mask_token: str = DEFAULT_MASK_TOKEN,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.image_root = Path(image_root) if image_root is not None else None
        self.transform = transform
        self._mask_caption = DiseaseAliasMasker(disease_aliases, mask_token=mask_token)
        rows, fields = _read_csv(self.csv_path)
        self.case_id_column, self.image_column, self.caption_column = _resolve_columns(
            fields, case_id_column, image_column, caption_column, self.csv_path
        )
        inferred_labels = tuple(label_columns or (field for field in fields if field.startswith("label_")))
        if not inferred_labels:
            raise ValueError(f"{self.csv_path}: no disease label columns")
        if any(column not in fields for column in inferred_labels):
            raise ValueError(f"{self.csv_path}: requested label columns are missing")
        self.class_order = tuple(inferred_labels)
        if class_order is not None and tuple(class_order) != self.class_order:
            raise ValueError(f"{self.csv_path}: label columns must exactly match training class_order")
        self._records = self._build_records(rows)

    def _build_records(self, rows: list[dict[str, str]]) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        seen: set[str] = set()
        for row_number, row in enumerate(rows, start=2):
            image_path = row[self.image_column].strip()
            case_id = row[self.case_id_column].strip() if self.case_id_column else Path(image_path).name
            if not case_id or case_id in seen:
                raise ValueError(f"{self.csv_path}:{row_number}: case_id must be non-empty and unique")
            seen.add(case_id)
            labels = _single_label(row, self.class_order, self.csv_path, row_number)
            records.append({"case_id": case_id, "image_path": image_path, "caption": row[self.caption_column], "disease_index": labels})
        return records

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        try:
            from PIL import Image
        except ImportError as error:
            raise ImportError("OpenSkinCAPDataset requires Pillow to load images") from error
        record = self._records[index]
        image = Image.open(self._image_path(record["image_path"])).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return {"case_id": record["case_id"], "image": image, "caption": self._mask_caption(record["caption"]), "disease_index": record["disease_index"]}

    def _image_path(self, image_path: str) -> Path:
        path = Path(image_path)
        if path.is_absolute():
            return path
        if self.image_root is None:
            raise ValueError("image_root is required for relative image paths")
        return self.image_root / path


def _read_csv(path: Path) -> tuple[list[dict[str, str]], tuple[str, ...]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: CSV must include a header")
        return list(reader), tuple(reader.fieldnames)


def _resolve_columns(fields: Sequence[str], case_id: str | None, image: str | None, caption: str | None, path: Path) -> tuple[str | None, str, str]:
    if len(fields) < 3:
        raise ValueError(f"{path}: expected image, caption, and label columns")
    resolved_image = image or ("image" if "image" in fields else fields[0])
    resolved_caption = caption or ("text" if "text" in fields else fields[1])
    resolved_case = case_id or ("case_id" if "case_id" in fields else None)
    if resolved_image not in fields or resolved_caption not in fields or (resolved_case is not None and resolved_case not in fields):
        raise ValueError(f"{path}: requested source column is missing")
    return resolved_case, resolved_image, resolved_caption


def _single_label(row: Mapping[str, str], columns: Sequence[str], path: Path, row_number: int) -> int:
    try:
        values = [int(row[column]) for column in columns]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path}:{row_number}: labels must be binary integers") from error
    if any(value not in (0, 1) for value in values) or sum(values) != 1:
        raise ValueError(f"{path}:{row_number}: Open Baseline requires exactly one positive binary disease label")
    return values.index(1)