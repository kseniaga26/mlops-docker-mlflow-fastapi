import sys
from unittest.mock import MagicMock, Mock

from common.schema import MODEL_NAME
from scripts import train


def test_retraining_registers_all_candidates(monkeypatch):
    fake_mlflow = MagicMock()
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
    monkeypatch.delenv("TRAIN_CONFIG_PATH", raising=False)
    monkeypatch.delenv("TRAIN_DATA_PATH", raising=False)
    monkeypatch.delenv("MLFLOW_MODEL_NAME", raising=False)

    candidates = [
        (Mock(), 0.9 if i % 8 == 2 else 0.7, f"models:/candidate-{i}", f"run-{i}")
        for i in range(16)
    ]
    monkeypatch.setattr(train, "train_model", Mock(side_effect=candidates))
    monkeypatch.setattr(train, "evaluate", Mock(return_value={"f1": 0.8}))
    register = Mock(side_effect=[str(i) for i in range(1, 17)])
    promote = Mock()
    monkeypatch.setattr(train, "register_candidate", register)
    monkeypatch.setattr(train, "promote_model", promote)

    train.main()
    train.main()

    assert register.call_count == 16
    assert {call.args[0] for call in register.call_args_list} == {
        f"models:/candidate-{i}" for i in range(16)
    }
    batches = [
        call.kwargs["tags"]["training_batch"] for call in register.call_args_list
    ]
    assert len(set(batches[:8])) == 1
    assert len(set(batches[8:])) == 1
    assert batches[0] != batches[8]
    assert all(call.args[1] == MODEL_NAME for call in register.call_args_list)
    assert [call.args[:2] for call in promote.call_args_list] == [
        (MODEL_NAME, "3"),
        (MODEL_NAME, "11"),
    ]
