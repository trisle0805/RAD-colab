"""Dataset masking and trainer metric integration tests."""

import csv
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from open_baseline.data import OpenSkinCAPDataset
from open_baseline.engine import OpenTrainer, OpenTrainerConfig


def _write_split(tmp_path: Path, name: str, rows, labels=("label_a", "label_b")) -> Path:
    path = tmp_path / name
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("image", "text", *labels))
        writer.writeheader(); writer.writerows(rows)
    return path


def test_open_dataset_masks_caption_and_derives_disease_index(tmp_path: Path) -> None:
    Image.new("RGB", (2, 2)).save(tmp_path / "one.png")
    csv_path = _write_split(tmp_path, "train.csv", [{"image": "one.png", "text": "Psoriasis and eczema are noted.", "label_a": 0, "label_b": 1}])
    dataset = OpenSkinCAPDataset(csv_path, disease_aliases={"psoriasis": [], "eczema": []}, image_root=tmp_path)

    row = dataset[0]
    assert dataset.class_order == ("label_a", "label_b")
    assert row["case_id"] == "one.png"
    assert row["disease_index"] == 1
    assert row["caption"] == "[DISEASE] and [DISEASE] are noted."


def test_open_dataset_rejects_non_single_labels_and_order_mismatch(tmp_path: Path) -> None:
    invalid = _write_split(tmp_path, "invalid.csv", [{"image": "a.png", "text": "x", "label_a": 1, "label_b": 1}])
    with pytest.raises(ValueError, match="exactly one"):
        OpenSkinCAPDataset(invalid, disease_aliases=[])
    reordered = _write_split(tmp_path, "reordered.csv", [{"image": "a.png", "text": "x", "label_b": 1, "label_a": 0}], labels=("label_b", "label_a"))
    with pytest.raises(ValueError, match="class_order"):
        OpenSkinCAPDataset(reordered, disease_aliases=[], class_order=("label_a", "label_b"))


class _TinyDataset(Dataset):
    def __len__(self): return 2
    def __getitem__(self, index):
        return {"case_id": str(index), "image": torch.zeros(1), "caption": "masked", "disease_index": index}


class _TinyModel(nn.Module):
    def __init__(self): super().__init__(); self.logits = nn.Parameter(torch.tensor([[3.0, 0.0], [0.0, 3.0]]))
    def forward(self, images, tokens): return {"logits": self.logits[: images.shape[0]]}


def test_trainer_exports_rad_aligned_multiclass_metrics(tmp_path: Path) -> None:
    trainer = OpenTrainer(model=_TinyModel(), tokenizer=lambda captions: {"attention_mask": torch.ones(len(captions), 1, dtype=torch.long)}, config=OpenTrainerConfig(device="cpu", learning_rate=1e-3, weight_decay=0.0, selection_metric="macro_f1", topk=(1, 2)), output_dir=tmp_path, run_config={}, class_order=["a", "b"])
    metrics = trainer.evaluate(DataLoader(_TinyDataset(), batch_size=2), artifact_name="val")
    assert metrics["macro_f1"] == pytest.approx(1.0)
    assert metrics["balanced_accuracy"] == pytest.approx(1.0)
    assert metrics["top1_accuracy"] == pytest.approx(1.0)
    assert metrics["mrr_at_2"] == pytest.approx(1.0)
    assert (tmp_path / "predictions" / "val.npz").is_file()