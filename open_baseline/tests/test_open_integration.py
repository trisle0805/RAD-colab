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
from open_baseline.engine.trainer import _canonical_selection_metric, _optimizer_groups


def _write_split(tmp_path: Path, name: str, rows, labels=("disease_a", "disease_b")) -> Path:
    path = tmp_path / name
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("image", "text", *labels))
        writer.writeheader(); writer.writerows(rows)
    return path


def test_open_dataset_masks_caption_and_derives_disease_index(tmp_path: Path) -> None:
    Image.new("RGB", (2, 2)).save(tmp_path / "one.png")
    csv_path = _write_split(tmp_path, "train.csv", [{"image": "one.png", "text": "Psoriasis and eczema are noted.", "disease_a": 0, "disease_b": 1}])
    dataset = OpenSkinCAPDataset(csv_path, disease_aliases={"psoriasis": [], "eczema": []}, image_root=tmp_path)

    row = dataset[0]
    assert dataset.class_order == ("disease_a", "disease_b")
    assert row["case_id"] == "one.png"
    assert row["disease_index"] == 1
    assert row["caption"] == "[DISEASE] and [DISEASE] are noted."


def test_open_dataset_named_schema_requires_explicit_label_columns(tmp_path: Path) -> None:
    Image.new("RGB", (2, 2)).save(tmp_path / "one.png")
    path = tmp_path / "named.csv"
    path.write_text("case_id,image,text,disease_a,disease_b\ncase-1,one.png,note,1,0\n", encoding="utf-8")
    dataset = OpenSkinCAPDataset(
        path,
        disease_aliases=[],
        image_root=tmp_path,
        label_columns=("disease_a", "disease_b"),
    )
    assert dataset.class_order == ("disease_a", "disease_b")
    assert dataset[0]["disease_index"] == 0


def test_open_dataset_rejects_non_single_labels_and_order_mismatch(tmp_path: Path) -> None:
    invalid = _write_split(tmp_path, "invalid.csv", [{"image": "a.png", "text": "x", "disease_a": 1, "disease_b": 1}])
    with pytest.raises(ValueError, match="exactly one"):
        OpenSkinCAPDataset(invalid, disease_aliases=[])
    reordered = _write_split(tmp_path, "reordered.csv", [{"image": "a.png", "text": "x", "disease_b": 1, "disease_a": 0}], labels=("disease_b", "disease_a"))
    with pytest.raises(ValueError, match="class_order"):
        OpenSkinCAPDataset(reordered, disease_aliases=[], class_order=("disease_a", "disease_b"))


class _TinyDataset(Dataset):
    def __len__(self): return 2
    def __getitem__(self, index):
        return {"case_id": str(index), "image": torch.zeros(1), "caption": "masked", "disease_index": index}


class _TinyModel(nn.Module):
    def __init__(self): super().__init__(); self.logits = nn.Parameter(torch.tensor([[3.0, 0.0], [0.0, 3.0]]))
    def forward(self, images, tokens): return {"logits": self.logits[: images.shape[0]]}


class _TinyBertModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList([nn.Linear(1, 1) for _ in range(12)])


class _GroupedModel(_TinyModel):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(1, 1)
        self.text_encoder = nn.Module()
        self.text_encoder.bert_model = _TinyBertModel()
        for parameter in self.text_encoder.parameters(): parameter.requires_grad_(False)
        for layer in self.text_encoder.bert_model.encoder.layer[-2:]: layer.requires_grad_(True)


def test_trainer_exports_rad_aligned_multiclass_metrics(tmp_path: Path) -> None:
    trainer = OpenTrainer(model=_GroupedModel(), tokenizer=lambda captions: {"attention_mask": torch.ones(len(captions), 1, dtype=torch.long)}, config=OpenTrainerConfig(device="cpu", head_lr=1e-3, bert_lr=1e-4, weight_decay=0.0, selection_metric="macro_f1", topk=(1, 2)), output_dir=tmp_path, run_config={}, class_order=["a", "b"])
    metrics = trainer.evaluate(DataLoader(_TinyDataset(), batch_size=2), artifact_name="val")
    assert metrics["macro_f1"] == pytest.approx(1.0)
    assert metrics["balanced_accuracy"] == pytest.approx(1.0)
    assert metrics["top1_accuracy"] == pytest.approx(1.0)
    assert metrics["mrr_at_2"] == pytest.approx(1.0)
    assert (tmp_path / "predictions" / "val.npz").is_file()


def test_optimizer_groups_and_selection_metric_aliases() -> None:
    model = _GroupedModel()
    config = OpenTrainerConfig(device="cpu", head_lr=1e-4, bert_lr=1e-5)
    groups = _optimizer_groups(model, config)
    assert [group["lr"] for group in groups] == [1e-4, 1e-5]
    assert {id(parameter) for group in groups for parameter in group["params"]} == {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    assert _canonical_selection_metric("accuracy") == "top1_accuracy"
    assert _canonical_selection_metric("top1") == "top1_accuracy"