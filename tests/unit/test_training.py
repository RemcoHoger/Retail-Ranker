"""Unit tests for ``src/retail_ranker/training.py``.

Covers CPU PyTorch DataLoader construction, ``train_dcn_model`` input validation,
deterministic reproducibility, toy learning sanity, lift calculation, disk
artifact persistence, nested MLflow logging (with mocked MLflow API), and
``main`` pipeline orchestration and fail-fast safety.

Dependencies:
    - ``pytest``, ``polars``, ``torch``, ``json``, ``math``, ``pathlib``, and
      ``unittest.mock``.
"""

from contextlib import contextmanager
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import polars as pl
import pytest
import torch

from retail_ranker.evaluation import PromotionDecision
from retail_ranker.features import (
    CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
    GLOBAL_COUNTRY_KEY,
    MAPPINGS_ARTIFACT_FILENAME,
    POPULARITY_ARTIFACT_FILENAME,
)
from retail_ranker.models import (
    HISTORY_AGGREGATION_MEAN,
    MODEL_ARTIFACT_FILENAME,
    DCNConfig,
    DCNRanker,
    load_model_artifact,
)
from retail_ranker.training import (
    METRICS_ARTIFACT_FILENAME,
    PARENT_RUN_NAME,
    PROMOTION_ARTIFACT_FILENAME,
    _apply_context_dropout,
    _compute_parent_lift_metrics,
    _persist_run_artifacts,
    build_dataloader,
    log_experiment_to_mlflow,
    main,
    train_dcn_model,
)
from retail_ranker.validation import PAD_UNK_IDX


def _make_ranking_df(n_rows: int = 5) -> pl.DataFrame:
    """Build a small valid ranking DataFrame for DataLoader and training tests."""
    return pl.DataFrame(
        {
            "candidate_item_idx": pl.Series([(i % 4) + 1 for i in range(n_rows)], dtype=pl.Int64),
            "history_item_indices": pl.Series(
                [[0] if i == 0 else [1, (i % 4) + 1] for i in range(n_rows)], dtype=pl.List(pl.Int64)
            ),
            "country_idx": pl.Series([(i % 2) + 1 for i in range(n_rows)], dtype=pl.Int64),
            "month": pl.Series([(i % 12) + 1 for i in range(n_rows)], dtype=pl.Int64),
            "label": pl.Series([1 if i % 2 == 0 else 0 for i in range(n_rows)], dtype=pl.Int8),
        }
    )


def _make_small_config(num_items: int = 4, num_countries: int = 2) -> DCNConfig:
    """Create a tiny DCNConfig for fast CPU unit tests."""
    return DCNConfig(
        num_items=num_items,
        num_countries=num_countries,
        item_emb_dim=4,
        country_emb_dim=2,
        month_emb_dim=2,
        num_cross_layers=1,
        mlp_hidden_dims=(4,),
        dropout=0.0,
    )


def _make_feature_outputs(*, include_histories: bool = True) -> dict:
    """Build a minimal self-consistent feature_outputs dictionary."""
    train_df = _make_ranking_df(n_rows=5)
    test_df = _make_ranking_df(n_rows=4)
    popularity_df = pl.DataFrame(
        {
            "country": [
                "UK",
                "UK",
                "France",
                GLOBAL_COUNTRY_KEY,
                GLOBAL_COUNTRY_KEY,
                GLOBAL_COUNTRY_KEY,
                GLOBAL_COUNTRY_KEY,
            ],
            "stock_code": ["SKU_1", "SKU_2", "SKU_3", "SKU_1", "SKU_2", "SKU_3", "SKU_4"],
            "popularity_score": [1.0, 0.5, 1.0, 1.0, 0.75, 0.5, 0.25],
        }
    )
    mappings = {
        "item_to_idx": {"SKU_1": 1, "SKU_2": 2, "SKU_3": 3, "SKU_4": 4},
        "country_to_idx": {"UK": 1, "France": 2},
    }
    outputs = {
        "train_ranking": train_df,
        "test_ranking": test_df,
        "popularity": popularity_df,
        "mappings": mappings,
    }
    if include_histories:
        outputs["customer_histories"] = pl.DataFrame(
            {
                "customer_id": pl.Series([100, 200], dtype=pl.Int64),
                "history_item_indices": pl.Series([[1, 2], [3]], dtype=pl.List(pl.Int64)),
            }
        )
    return outputs


def _make_mock_mlflow():
    """Create a run-stack-aware mock mlflow module recording per-run lifecycle calls."""
    mock_mlflow = mock.MagicMock()
    run_counter = {"count": 0}
    started_runs: list[tuple[str | None, bool, str]] = []
    active_stack: list[dict] = []
    runs_by_name: dict[str, dict] = {}

    def _current_run() -> dict:
        assert active_stack, "MLflow logging call occurred with no active run"
        return active_stack[-1]

    @contextmanager
    def _fake_start_run(run_name=None, nested=False):
        run_counter["count"] += 1
        run_id = f"run-{run_counter['count']}"
        record = {
            "run_name": run_name,
            "nested": nested,
            "run_id": run_id,
            "tags": {},
            "params": {},
            "metrics": {},
            "step_metrics": [],
            "artifacts": [],
        }
        started_runs.append((run_name, nested, run_id))
        runs_by_name[str(run_name)] = record
        active_stack.append(record)
        try:
            yield SimpleNamespace(info=SimpleNamespace(run_id=run_id))
        finally:
            active_stack.pop()

    mock_mlflow.start_run.side_effect = _fake_start_run
    mock_mlflow.set_tags.side_effect = lambda tags: _current_run()["tags"].update(tags)
    mock_mlflow.log_params.side_effect = lambda params: _current_run()["params"].update(params)
    mock_mlflow.log_metrics.side_effect = lambda metrics: _current_run()["metrics"].update(metrics)
    mock_mlflow.log_metric.side_effect = lambda key, val, step=None: _current_run()["step_metrics"].append(
        (key, val, step)
    )
    mock_mlflow.log_artifact.side_effect = lambda path: _current_run()["artifacts"].append(path)
    mock_mlflow._started_runs = started_runs
    mock_mlflow._runs_by_name = runs_by_name
    return mock_mlflow


# ---------------------------------------------------------------------------
# build_dataloader
# ---------------------------------------------------------------------------


def test_build_dataloader_sequential_and_seeded_shuffle():
    df = _make_ranking_df(n_rows=5)

    # Sequential loader preserves exact row order and keeps final partial batch (sizes 2, 2, 1).
    seq_loader = build_dataloader(df, batch_size=2, shuffle=False, max_history_len=3, seed=42)
    seq_batches = list(seq_loader)
    assert [batch[0].shape[0] for batch in seq_batches] == [2, 2, 1]

    cand, hist, country, month, label = seq_batches[0]
    assert cand.dtype == torch.long
    assert hist.dtype == torch.long and hist.shape == (2, 3)
    assert country.dtype == torch.long
    assert month.dtype == torch.long
    assert label.dtype == torch.float32
    assert torch.cat([b[0] for b in seq_batches]).tolist() == df["candidate_item_idx"].to_list()
    assert torch.cat([b[1] for b in seq_batches]).tolist() == [
        [0, 0, 0],
        [1, 2, 0],
        [1, 3, 0],
        [1, 4, 0],
        [1, 1, 0],
    ]
    assert torch.cat([b[2] for b in seq_batches]).tolist() == df["country_idx"].to_list()
    assert torch.cat([b[3] for b in seq_batches]).tolist() == df["month"].to_list()
    assert torch.cat([b[4] for b in seq_batches]).tolist() == [float(v) for v in df["label"].to_list()]

    # Boundary batch sizes: batch_size > len(df) yields a single batch; batch_size == 1 yields len(df) batches.
    assert [b[0].shape[0] for b in build_dataloader(df, batch_size=32, shuffle=False, max_history_len=3)] == [5]
    assert [b[0].shape[0] for b in build_dataloader(df, batch_size=1, shuffle=False, max_history_len=3)] == [1] * 5

    # Shuffled loader is deterministic with identical seed, yields every row once, and varies across seeds.
    large_df = _make_ranking_df(n_rows=20)
    shuf_a = list(build_dataloader(large_df, batch_size=6, shuffle=True, max_history_len=3, seed=123))
    shuf_b = list(build_dataloader(large_df, batch_size=6, shuffle=True, max_history_len=3, seed=123))
    shuf_diff = list(build_dataloader(large_df, batch_size=6, shuffle=True, max_history_len=3, seed=999))
    for batch_a, batch_b in zip(shuf_a, shuf_b):
        for tensor_a, tensor_b in zip(batch_a, batch_b):
            assert torch.equal(tensor_a, tensor_b)
    order_a = torch.cat([b[0] for b in shuf_a]).tolist()
    order_diff = torch.cat([b[0] for b in shuf_diff]).tolist()
    assert sorted(order_a) == sorted(large_df["candidate_item_idx"].to_list())
    assert order_a != order_diff


# ---------------------------------------------------------------------------
# Context dropout helpers & train_dcn_model
# ---------------------------------------------------------------------------


def test_apply_context_dropout_masks_independently_deterministically_without_mutating():
    country = torch.arange(1, 501, dtype=torch.long)
    month = (torch.arange(500, dtype=torch.long) % 12) + 1
    country_orig = country.clone()
    month_orig = month.clone()

    # context_dropout == 0.0 returns inputs unchanged without consuming generator state.
    unchanged_c, unchanged_m = _apply_context_dropout(country, month, 0.0, torch.Generator().manual_seed(42))
    assert torch.equal(unchanged_c, country_orig)
    assert torch.equal(unchanged_m, month_orig)

    # Positive dropout masks country_idx and month independently to PAD_UNK_IDX without mutating sources.
    out_c1, out_m1 = _apply_context_dropout(country, month, 0.25, torch.Generator().manual_seed(42))
    out_c2, out_m2 = _apply_context_dropout(country, month, 0.25, torch.Generator().manual_seed(42))
    out_c_diff, out_m_diff = _apply_context_dropout(country, month, 0.25, torch.Generator().manual_seed(99))

    assert torch.equal(country, country_orig)
    assert torch.equal(month, month_orig)
    assert torch.equal(out_c1, out_c2)
    assert torch.equal(out_m1, out_m2)
    assert not torch.equal(out_c1, out_c_diff)
    assert not torch.equal(out_m1, out_m_diff)

    c_zero_mask = out_c1 == PAD_UNK_IDX
    m_zero_mask = out_m1 == PAD_UNK_IDX
    assert c_zero_mask.any() and (~c_zero_mask).any()
    assert m_zero_mask.any() and (~m_zero_mask).any()
    assert not torch.equal(c_zero_mask, m_zero_mask)
    assert torch.equal(out_c1[~c_zero_mask], country_orig[~c_zero_mask])
    assert torch.equal(out_m1[~m_zero_mask], month_orig[~m_zero_mask])


def test_train_dcn_model_contract_reproducibility_learning_sanity_and_callback():
    # Verifies return types, eval() mode, finite weighted losses across uneven batches,
    # 1-indexed on_epoch_end callback, deterministic reproducibility under a fixed seed,
    # context dropout effect, and deterministic loss decrease on a learnable toy task.
    df = _make_ranking_df(n_rows=3)
    cfg = _make_small_config(num_items=4, num_countries=2)
    callback_events: list[tuple[int, float]] = []

    model_a, history_a = train_dcn_model(
        df,
        cfg,
        epochs=2,
        batch_size=2,
        learning_rate=1e-2,
        weight_decay=0.0,
        max_history_len=3,
        seed=42,
        on_epoch_end=lambda epoch, loss: callback_events.append((epoch, loss)),
    )
    model_b, history_b = train_dcn_model(
        df,
        cfg,
        epochs=2,
        batch_size=2,
        learning_rate=1e-2,
        weight_decay=0.0,
        max_history_len=3,
        seed=42,
    )

    assert isinstance(model_a, DCNRanker)
    assert model_a.training is False
    assert set(history_a.keys()) == {"train_loss"}
    assert len(history_a["train_loss"]) == 2
    assert all(isinstance(v, float) and math.isfinite(v) for v in history_a["train_loss"])
    assert callback_events == [(1, history_a["train_loss"][0]), (2, history_a["train_loss"][1])]
    assert history_a["train_loss"] == pytest.approx(history_b["train_loss"])
    for key, tensor in model_a.state_dict().items():
        assert torch.equal(tensor, model_b.state_dict()[key])

    # Learning sanity check on a clean separable toy task (items 1, 2 -> label 1; items 3, 4 -> label 0).
    toy_df = pl.DataFrame(
        {
            "candidate_item_idx": pl.Series([1, 2, 3, 4] * 8, dtype=pl.Int64),
            "history_item_indices": pl.Series([[1, 2], [1, 2], [3, 4], [3, 4]] * 8, dtype=pl.List(pl.Int64)),
            "country_idx": pl.Series([1, 1, 2, 2] * 8, dtype=pl.Int64),
            "month": pl.Series([6, 6, 12, 12] * 8, dtype=pl.Int64),
            "label": pl.Series([1, 1, 0, 0] * 8, dtype=pl.Int8),
        }
    )
    learned_model, learned_history = train_dcn_model(
        toy_df,
        cfg,
        epochs=15,
        batch_size=8,
        learning_rate=5e-2,
        weight_decay=0.0,
        context_dropout=0.0,
        max_history_len=2,
        seed=42,
    )
    assert learned_history["train_loss"][-1] < learned_history["train_loss"][0] * 0.5
    probs = learned_model.predict_proba(
        torch.tensor([1, 2, 3, 4], dtype=torch.long),
        torch.tensor([[1, 2], [1, 2], [3, 4], [3, 4]], dtype=torch.long),
        torch.tensor([1, 1, 2, 2], dtype=torch.long),
        torch.tensor([6, 6, 12, 12], dtype=torch.long),
    )
    assert float(probs[0]) > 0.7 and float(probs[1]) > 0.7
    assert float(probs[2]) < 0.3 and float(probs[3]) < 0.3

    # Mean-pooling configuration also satisfies the same contract.
    mean_cfg = DCNConfig(
        num_items=4,
        num_countries=2,
        item_emb_dim=4,
        country_emb_dim=2,
        month_emb_dim=2,
        num_cross_layers=1,
        mlp_hidden_dims=(4,),
        dropout=0.0,
        history_aggregation=HISTORY_AGGREGATION_MEAN,
    )
    mean_model, mean_history = train_dcn_model(df, mean_cfg, epochs=1, batch_size=2, max_history_len=3, seed=42)
    assert mean_model.training is False
    assert len(mean_history["train_loss"]) == 1 and math.isfinite(mean_history["train_loss"][0])

    # Context dropout is deterministic under a fixed seed and produces distinct weights from 0.0 dropout.
    large_df = _make_ranking_df(n_rows=40)
    df_snapshot = large_df.clone()
    drop_a, drop_hist_a = train_dcn_model(
        large_df, cfg, epochs=2, batch_size=8, learning_rate=1e-2, context_dropout=0.5, max_history_len=3, seed=7
    )
    drop_b, drop_hist_b = train_dcn_model(
        large_df, cfg, epochs=2, batch_size=8, learning_rate=1e-2, context_dropout=0.5, max_history_len=3, seed=7
    )
    no_drop, _ = train_dcn_model(
        large_df, cfg, epochs=2, batch_size=8, learning_rate=1e-2, context_dropout=0.0, max_history_len=3, seed=7
    )
    assert large_df.equals(df_snapshot)
    assert drop_hist_a["train_loss"] == pytest.approx(drop_hist_b["train_loss"])
    for key, tensor in drop_a.state_dict().items():
        assert torch.equal(tensor, drop_b.state_dict()[key])
    assert any(not torch.equal(drop_a.state_dict()[k], no_drop.state_dict()[k]) for k in no_drop.state_dict())


def test_train_dcn_model_rejects_invalid_hyperparams_and_oob_indices():
    df = _make_ranking_df(n_rows=3)
    cfg = _make_small_config(num_items=4, num_countries=2)

    with pytest.raises(TypeError, match="Expected a DCNConfig"):
        train_dcn_model(df, "bad_config")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="epochs must be >= 1"):
        train_dcn_model(df, cfg, epochs=0)
    with pytest.raises(TypeError, match="epochs must be an int"):
        train_dcn_model(df, cfg, epochs=True)

    for bad_lr in (0.0, -1e-3, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            train_dcn_model(df, cfg, learning_rate=bad_lr)
    with pytest.raises(TypeError, match="learning_rate must be a real number"):
        train_dcn_model(df, cfg, learning_rate=True)  # type: ignore[arg-type]

    for bad_wd in (-1e-4, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            train_dcn_model(df, cfg, weight_decay=bad_wd)
    with pytest.raises(TypeError, match="weight_decay must be a real number"):
        train_dcn_model(df, cfg, weight_decay=False)  # type: ignore[arg-type]

    for bad_cd in (-0.1, 1.0, float("nan")):
        with pytest.raises(ValueError):
            train_dcn_model(df, cfg, context_dropout=bad_cd)
    with pytest.raises(TypeError, match="context_dropout must be a real number"):
        train_dcn_model(df, cfg, context_dropout=True)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="seed must be an int"):
        train_dcn_model(df, cfg, seed=3.14)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="on_epoch_end must be callable or None"):
        train_dcn_model(df, cfg, on_epoch_end="not_callable")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="batch_size must be >= 1"):
        train_dcn_model(df, cfg, epochs=1, batch_size=0)

    with pytest.raises(ValueError, match="max_history_len must be >= 1"):
        train_dcn_model(df, cfg, epochs=1, max_history_len=0)

    oob_cand_df = df.with_columns(pl.lit(99, dtype=pl.Int64).alias("candidate_item_idx"))
    with pytest.raises(
        ValueError, match="candidate_item_idx \\(99\\) exceeds config.num_items \\(4\\) for DCN training"
    ):
        train_dcn_model(oob_cand_df, cfg, epochs=1)

    oob_hist_df = df.with_columns(pl.Series("history_item_indices", [[9], [1], [2]], dtype=pl.List(pl.Int64)))
    with pytest.raises(
        ValueError, match="history_item_indices value \\(9\\) exceeds config.num_items \\(4\\) for DCN training"
    ):
        train_dcn_model(oob_hist_df, cfg, epochs=1)

    oob_country_df = df.with_columns(pl.lit(5, dtype=pl.Int64).alias("country_idx"))
    with pytest.raises(ValueError, match="country_idx \\(5\\) exceeds config.num_countries \\(2\\) for DCN training"):
        train_dcn_model(oob_country_df, cfg, epochs=1)


# ---------------------------------------------------------------------------
# Pure MLflow & artifact helper functions
# ---------------------------------------------------------------------------


def test_compute_parent_lift_metrics_handles_full_partial_and_missing():
    full = {
        "popularity": {"hit_rate_at_k": 0.25, "ndcg_at_k": 0.15},
        "dcn": {"hit_rate_at_k": 0.40, "ndcg_at_k": 0.10},
    }
    lifts = _compute_parent_lift_metrics(full)
    assert lifts["hit_rate_lift_at_k"] == pytest.approx(0.15)
    assert lifts["ndcg_lift_at_k"] == pytest.approx(-0.05)

    only_hr = {
        "popularity": {"hit_rate_at_k": 0.2},
        "dcn": {"hit_rate_at_k": 0.5},
    }
    assert _compute_parent_lift_metrics(only_hr) == {"hit_rate_lift_at_k": pytest.approx(0.3)}
    only_ndcg = {
        "popularity": {"ndcg_at_k": 0.1},
        "dcn": {"ndcg_at_k": 0.35},
    }
    assert _compute_parent_lift_metrics(only_ndcg) == {"ndcg_lift_at_k": pytest.approx(0.25)}
    assert _compute_parent_lift_metrics({"dcn": {"hit_rate_at_k": 0.5}}) == {}
    assert _compute_parent_lift_metrics({"popularity": {"hit_rate_at_k": 0.5}}) == {}
    assert _compute_parent_lift_metrics({}) == {}


# ---------------------------------------------------------------------------
# log_experiment_to_mlflow
# ---------------------------------------------------------------------------


def test_log_experiment_to_mlflow_logs_nested_runs_params_metrics_and_artifacts(tmp_path: Path):
    cfg = _make_small_config()
    model_file = tmp_path / MODEL_ARTIFACT_FILENAME
    pop_file = tmp_path / POPULARITY_ARTIFACT_FILENAME
    metrics_file = tmp_path / METRICS_ARTIFACT_FILENAME
    for f in (model_file, pop_file, metrics_file):
        f.write_text("payload", encoding="utf-8")

    mock_mlflow = _make_mock_mlflow()
    metrics = {
        "popularity": {"hit_rate_at_k": 0.2, "ndcg_at_k": 0.1},
        "dcn": {"hit_rate_at_k": 0.5, "ndcg_at_k": 0.3, "bce_loss": 0.4},
        "custom_empty": {},
    }

    with mock.patch("retail_ranker.training.mlflow", mock_mlflow):
        run_id = log_experiment_to_mlflow(
            config=cfg,
            training_params={"epochs": 2, "eval_k": 10, "seed": 42},
            training_history={"train_loss": [0.6, 0.4]},
            metrics=metrics,
            experiment_name="test-exp",
            tracking_uri=tmp_path / "mlruns",
            artifact_paths=[model_file, pop_file, metrics_file],
        )

    assert run_id == "run-1"
    mock_mlflow.set_tracking_uri.assert_called_once_with(str(tmp_path / "mlruns"))
    mock_mlflow.set_experiment.assert_called_once_with("test-exp")
    assert mock_mlflow._started_runs == [
        (PARENT_RUN_NAME, False, "run-1"),
        ("popularity-baseline", True, "run-2"),
        ("dcn-ranker", True, "run-3"),
        ("custom_empty", True, "run-4"),
    ]
    # Verify exact per-run routing of tags, params, metrics, step metrics, and artifacts.
    parent_rec = mock_mlflow._runs_by_name[PARENT_RUN_NAME]
    assert parent_rec["tags"] == {"run_role": "pipeline"}
    assert parent_rec["params"] == {"eval_k": 10, "seed": 42}
    assert parent_rec["metrics"] == {"hit_rate_lift_at_k": pytest.approx(0.3), "ndcg_lift_at_k": pytest.approx(0.2)}
    assert parent_rec["step_metrics"] == []
    assert parent_rec["artifacts"] == [str(metrics_file)]

    pop_rec = mock_mlflow._runs_by_name["popularity-baseline"]
    assert pop_rec["tags"] == {"run_role": "model", "model_type": "PopularityRanker"}
    assert pop_rec["params"] == {"eval_k": 10, "seed": 42}
    assert pop_rec["metrics"] == metrics["popularity"]
    assert pop_rec["step_metrics"] == []
    assert pop_rec["artifacts"] == [str(pop_file)]

    dcn_rec = mock_mlflow._runs_by_name["dcn-ranker"]
    assert dcn_rec["tags"] == {"run_role": "model", "model_type": "DCNRanker"}
    assert dcn_rec["params"]["epochs"] == 2
    assert dcn_rec["params"]["mlp_hidden_dims"] == "(4,)"
    assert dcn_rec["metrics"] == metrics["dcn"]
    assert dcn_rec["step_metrics"] == [("train_loss", 0.6, 1), ("train_loss", 0.4, 2)]
    assert dcn_rec["artifacts"] == [str(model_file)]

    custom_rec = mock_mlflow._runs_by_name["custom_empty"]
    assert custom_rec["tags"] == {"run_role": "model", "model_type": "custom_empty"}
    assert custom_rec["params"] == {"eval_k": 10, "seed": 42}
    assert custom_rec["metrics"] == {}
    assert custom_rec["artifacts"] == []

    # Optional PromotionDecision attaches quality-gate tags to parent run.
    promoted_mlflow = _make_mock_mlflow()
    decision = PromotionDecision(
        champion_model="popularity",
        dcn_promoted=False,
        metric_name="ndcg_at_k",
        dcn_score=0.1,
        popularity_score=0.3,
        lift=-0.2,
        min_lift=0.0,
    )
    with mock.patch("retail_ranker.training.mlflow", promoted_mlflow):
        log_experiment_to_mlflow(
            config=cfg,
            training_params={"epochs": 1},
            training_history={"train_loss": [0.5]},
            metrics=metrics,
            promotion=decision,
        )
    assert promoted_mlflow._runs_by_name[PARENT_RUN_NAME]["tags"] == {
        "run_role": "pipeline",
        "champion_model": "popularity",
        "dcn_promoted": "false",
        "quality_gate": "demoted",
    }


# ---------------------------------------------------------------------------
# _persist_run_artifacts
# ---------------------------------------------------------------------------


def test_persist_run_artifacts_writes_full_bundle_without_histories_and_when_prepersisted(tmp_path: Path):
    model = DCNRanker(_make_small_config())
    metrics = {
        "popularity": {"hit_rate_at_k": 0.2, "ndcg_at_k": 0.1},
        "dcn": {"hit_rate_at_k": 0.4, "ndcg_at_k": 0.2, "bce_loss": 0.5},
    }

    # Case 1: features_already_persisted=False WITH customer_histories -> 5 files persisted.
    dir_full = tmp_path / "full"
    paths_full = _persist_run_artifacts(
        dir_full, model, metrics, _make_feature_outputs(include_histories=True), features_already_persisted=False
    )
    assert {p.name for p in paths_full} == {
        MODEL_ARTIFACT_FILENAME,
        METRICS_ARTIFACT_FILENAME,
        POPULARITY_ARTIFACT_FILENAME,
        MAPPINGS_ARTIFACT_FILENAME,
        CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
    }
    assert all(p.is_file() for p in paths_full)
    assert json.loads((dir_full / METRICS_ARTIFACT_FILENAME).read_text(encoding="utf-8")) == metrics
    assert load_model_artifact(dir_full / MODEL_ARTIFACT_FILENAME).config == model.config

    # Case 2: features_already_persisted=False WITHOUT customer_histories -> 4 files persisted.
    dir_no_hist = tmp_path / "no_hist"
    paths_no_hist = _persist_run_artifacts(
        dir_no_hist, model, metrics, _make_feature_outputs(include_histories=False), features_already_persisted=False
    )
    assert {p.name for p in paths_no_hist} == {
        MODEL_ARTIFACT_FILENAME,
        METRICS_ARTIFACT_FILENAME,
        POPULARITY_ARTIFACT_FILENAME,
        MAPPINGS_ARTIFACT_FILENAME,
    }

    # Case 3: features_already_persisted=True -> only writes model + metrics, skips re-writing feature files.
    dir_pre = tmp_path / "prepersisted"
    dir_pre.mkdir()
    (dir_pre / POPULARITY_ARTIFACT_FILENAME).write_text("existing", encoding="utf-8")
    paths_pre = _persist_run_artifacts(
        dir_pre, model, metrics, _make_feature_outputs(include_histories=True), features_already_persisted=True
    )
    assert {p.name for p in paths_pre} == {
        MODEL_ARTIFACT_FILENAME,
        METRICS_ARTIFACT_FILENAME,
        POPULARITY_ARTIFACT_FILENAME,
    }
    assert (dir_pre / POPULARITY_ARTIFACT_FILENAME).read_text(encoding="utf-8") == "existing"


# ---------------------------------------------------------------------------
# main (orchestration & validation)
# ---------------------------------------------------------------------------


def test_main_computes_features_when_none_and_logs_nested_mlflow_runs(tmp_path: Path):
    feature_outputs = _make_feature_outputs()
    fake_model = DCNRanker(_make_small_config())
    fake_metrics = {
        "popularity": {"hit_rate_at_k": 0.2, "ndcg_at_k": 0.1},
        "dcn": {"hit_rate_at_k": 0.5, "ndcg_at_k": 0.3, "bce_loss": 0.4},
    }
    mock_mlflow = _make_mock_mlflow()

    def _fake_feature_pipeline(max_history_len, seed, artifacts_dir):
        # Simulate feature pipeline pre-persisting serving artifacts into artifacts_dir.
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        feature_outputs["popularity"].write_parquet(artifacts_dir / POPULARITY_ARTIFACT_FILENAME)
        (artifacts_dir / MAPPINGS_ARTIFACT_FILENAME).write_text(
            json.dumps(feature_outputs["mappings"]), encoding="utf-8"
        )
        feature_outputs["customer_histories"].write_parquet(artifacts_dir / CUSTOMER_HISTORIES_ARTIFACT_FILENAME)
        return feature_outputs

    def _fake_train(**kwargs):
        # Trigger live on_epoch_end callback wired inside main().
        if kwargs.get("on_epoch_end") is not None:
            kwargs["on_epoch_end"](1, 0.55)
        return fake_model, {"train_loss": [0.55]}

    artifacts_dir = tmp_path / "models"
    tracking_uri = tmp_path / "mlruns"

    with (
        mock.patch("retail_ranker.training.run_feature_pipeline", side_effect=_fake_feature_pipeline) as mock_feat,
        mock.patch("retail_ranker.training.train_dcn_model", side_effect=_fake_train) as mock_train,
        mock.patch("retail_ranker.training.evaluate_ranking_models", return_value=fake_metrics),
        mock.patch("retail_ranker.training.mlflow", mock_mlflow),
    ):
        result = main(
            feature_outputs=None,
            artifacts_dir=artifacts_dir,
            epochs=1,
            batch_size=2,
            context_dropout=0.15,
            max_history_len=3,
            eval_k=2,
            num_eval_negatives=2,
            seed=42,
            enable_mlflow=True,
            mlflow_experiment_name="unit-exp",
            mlflow_tracking_uri=tracking_uri,
        )

    mock_feat.assert_called_once_with(max_history_len=3, seed=42, artifacts_dir=artifacts_dir)
    assert mock_train.call_args.kwargs["context_dropout"] == 0.15
    assert result["mlflow_run_id"] == "run-1"
    assert {p.name for p in result["artifact_paths"]} == {
        MODEL_ARTIFACT_FILENAME,
        METRICS_ARTIFACT_FILENAME,
        PROMOTION_ARTIFACT_FILENAME,
        POPULARITY_ARTIFACT_FILENAME,
        MAPPINGS_ARTIFACT_FILENAME,
        CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
    }
    mock_mlflow.set_tracking_uri.assert_called_once_with(str(tracking_uri))
    mock_mlflow.set_experiment.assert_called_once_with("unit-exp")
    assert mock_mlflow._started_runs == [
        (PARENT_RUN_NAME, False, "run-1"),
        ("dcn-ranker", True, "run-2"),
        ("popularity-baseline", True, "run-3"),
    ]
    # Verify exact per-run routing in main(): parent vs dcn-ranker vs popularity-baseline.
    parent_rec = mock_mlflow._runs_by_name[PARENT_RUN_NAME]
    assert parent_rec["tags"] == {
        "run_role": "pipeline",
        "champion_model": "dcn",
        "dcn_promoted": "true",
        "quality_gate": "passed",
    }
    assert parent_rec["params"] == {"eval_k": 2, "num_eval_negatives": 2, "max_history_len": 3, "seed": 42}
    assert parent_rec["metrics"] == {"hit_rate_lift_at_k": pytest.approx(0.3), "ndcg_lift_at_k": pytest.approx(0.2)}
    assert parent_rec["step_metrics"] == []
    assert {Path(p).name for p in parent_rec["artifacts"]} == {
        METRICS_ARTIFACT_FILENAME,
        PROMOTION_ARTIFACT_FILENAME,
        MAPPINGS_ARTIFACT_FILENAME,
        CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
    }

    dcn_rec = mock_mlflow._runs_by_name["dcn-ranker"]
    assert dcn_rec["tags"] == {"run_role": "model", "model_type": "DCNRanker"}
    assert dcn_rec["params"]["epochs"] == 1
    assert dcn_rec["params"]["context_dropout"] == 0.15
    assert dcn_rec["params"]["num_items"] == 4
    assert dcn_rec["params"]["num_countries"] == 2
    assert dcn_rec["step_metrics"] == [("train_loss", 0.55, 1)]
    assert dcn_rec["metrics"] == fake_metrics["dcn"]
    assert [Path(p).name for p in dcn_rec["artifacts"]] == [MODEL_ARTIFACT_FILENAME]

    pop_rec = mock_mlflow._runs_by_name["popularity-baseline"]
    assert pop_rec["tags"] == {"run_role": "model", "model_type": "PopularityRanker"}
    assert pop_rec["params"] == {"eval_k": 2, "num_eval_negatives": 2, "max_history_len": 3, "seed": 42}
    assert pop_rec["metrics"] == fake_metrics["popularity"]
    assert pop_rec["step_metrics"] == []
    assert [Path(p).name for p in pop_rec["artifacts"]] == [POPULARITY_ARTIFACT_FILENAME]


def test_main_persists_precomputed_features_uses_max_mapping_index_and_ignores_mlflow_args_when_disabled(
    tmp_path: Path,
):
    feature_outputs = _make_feature_outputs(include_histories=True)
    # Non-contiguous mapping index (max=10, len=4) verifies DCNConfig uses max(), not len().
    feature_outputs["mappings"]["item_to_idx"] = {"SKU_1": 1, "SKU_2": 2, "SKU_3": 3, "SKU_4": 10}
    fake_model = DCNRanker(_make_small_config(num_items=10, num_countries=2))
    fake_metrics = {
        "popularity": {"hit_rate_at_k": 0.2, "ndcg_at_k": 0.1},
        "dcn": {"hit_rate_at_k": 0.4, "ndcg_at_k": 0.2, "bce_loss": 0.5},
    }
    artifacts_dir = tmp_path / "bundle"

    with (
        mock.patch("retail_ranker.training.train_dcn_model", return_value=(fake_model, {"train_loss": [0.5]})) as m_tr,
        mock.patch("retail_ranker.training.evaluate_ranking_models", return_value=fake_metrics),
    ):
        result = main(
            feature_outputs=feature_outputs,
            artifacts_dir=artifacts_dir,
            epochs=1,
            batch_size=2,
            max_history_len=3,
            eval_k=2,
            num_eval_negatives=2,
            enable_mlflow=False,
            # Empty MLflow arguments must be ignored when enable_mlflow=False.
            mlflow_experiment_name="",
            mlflow_tracking_uri="",
        )

    assert m_tr.call_args.kwargs["config"].num_items == 10
    assert result["mlflow_run_id"] is None
    assert result["promotion"]["dcn_promoted"] is True
    assert result["promotion"]["champion_model"] == "dcn"
    assert {p.name for p in result["artifact_paths"]} == {
        MODEL_ARTIFACT_FILENAME,
        METRICS_ARTIFACT_FILENAME,
        PROMOTION_ARTIFACT_FILENAME,
        POPULARITY_ARTIFACT_FILENAME,
        MAPPINGS_ARTIFACT_FILENAME,
        CUSTOMER_HISTORIES_ARTIFACT_FILENAME,
    }
    assert all(p.is_file() for p in result["artifact_paths"])

    # Demotion branch logs warning and writes champion_model='popularity' into promotion.json.
    demote_dir = tmp_path / "demote_bundle"
    demote_metrics = {
        "popularity": {"hit_rate_at_k": 0.6, "ndcg_at_k": 0.4},
        "dcn": {"hit_rate_at_k": 0.2, "ndcg_at_k": 0.1, "bce_loss": 0.7},
    }
    with (
        mock.patch("retail_ranker.training.train_dcn_model", return_value=(fake_model, {"train_loss": [0.5]})),
        mock.patch("retail_ranker.training.evaluate_ranking_models", return_value=demote_metrics),
    ):
        demote_result = main(
            feature_outputs=feature_outputs,
            artifacts_dir=demote_dir,
            epochs=1,
            batch_size=2,
            max_history_len=3,
            eval_k=2,
            num_eval_negatives=2,
            enable_mlflow=False,
        )
    assert demote_result["promotion"]["dcn_promoted"] is False
    assert demote_result["promotion"]["champion_model"] == "popularity"
    assert json.loads((demote_dir / PROMOTION_ARTIFACT_FILENAME).read_text(encoding="utf-8"))["dcn_promoted"] is False


def test_main_rejects_invalid_feature_outputs_and_avoids_orphan_mlflow_runs():
    valid_outputs = _make_feature_outputs()

    with pytest.raises(TypeError, match="feature_outputs must be a dict or None"):
        main(feature_outputs="not_a_dict", artifacts_dir=None, enable_mlflow=False)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="feature_outputs is missing required keys"):
        main(feature_outputs={"train_ranking": valid_outputs["train_ranking"]}, artifacts_dir=None, enable_mlflow=False)

    # Empty country_to_idx or item_to_idx must fail DCNConfig validation BEFORE opening any MLflow run.
    for empty_mappings, err_pattern in (
        ({"item_to_idx": {"SKU_1": 1}, "country_to_idx": {}}, "num_countries must be >= 1"),
        ({"item_to_idx": {}, "country_to_idx": {"UK": 1}}, "num_items must be >= 1"),
    ):
        fail_mlflow = _make_mock_mlflow()
        with mock.patch("retail_ranker.training.mlflow", fail_mlflow):
            with pytest.raises(ValueError, match=err_pattern):
                main(
                    feature_outputs={**valid_outputs, "mappings": empty_mappings},
                    artifacts_dir=None,
                    enable_mlflow=True,
                    mlflow_experiment_name="no-orphan-exp",
                )
        fail_mlflow.set_tracking_uri.assert_not_called()
        fail_mlflow.set_experiment.assert_not_called()
        fail_mlflow.start_run.assert_not_called()
