import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from proposition.engine.mimic_evaluation import save_mimic_evaluation


def test_export_mimic_evaluation_and_validate_ids(tmp_path):
    labels = ['a', 'b']
    pd.DataFrame({'path': ['001.png', '002.png'], 'text': ['x', 'y'], 'a': [1, 0], 'b': [0, 1]}).to_csv(tmp_path / 'test.csv', index=False)
    pd.DataFrame({'image_id': ['001', '002']}).to_csv(tmp_path / 'ids_test.csv', index=False)
    result = SimpleNamespace(gt=torch.tensor([[1, 0], [0, 1]]), pred_proposition=torch.tensor([[0.8, 0.4], [0.2, 0.6]]))
    save_mimic_evaluation(result, tmp_path / 'test.csv', labels, tmp_path)
    out = tmp_path / 'evaluation_best'
    predictions = pd.read_csv(out / 'predictions_test.csv', dtype={'image_id': str})
    assert predictions.image_id.tolist() == ['001', '002']
    np.testing.assert_allclose(predictions[['p_a', 'p_b']].sum(axis=1), 1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(predictions[['s_a', 's_b']], result.pred_proposition.numpy())
    metrics = json.loads((out / 'metrics_test.json').read_text())
    assert metrics['macro_f1'] == 1.0
    assert metrics['macro_auroc_ovr'] == metrics['macro_auroc_ovr_normalized'] == 1.0
    pd.DataFrame({'image_id': ['002', '001']}).to_csv(tmp_path / 'ids_test.csv', index=False)
    with pytest.raises(ValueError, match='IDs'):
        save_mimic_evaluation(result, tmp_path / 'test.csv', labels, tmp_path)
