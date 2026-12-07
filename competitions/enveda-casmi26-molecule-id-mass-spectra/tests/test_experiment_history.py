"""Experiment DAG contracts using small, synthetic ledgers."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[1] / "src" / "experiment_history.py"
SPEC = importlib.util.spec_from_file_location("experiment_history", MODULE)
assert SPEC and SPEC.loader
history = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(history)


def fixture_root(tmp_path: Path) -> Path:
    root = tmp_path / "competition"
    strategy = root / "strategy"
    strategy.mkdir(parents=True)
    (strategy / "experiments.md").write_text("| EXP-base | baseline |\n")
    (strategy / "cv-results.jsonl").write_text(
        json.dumps({
            "experiment_id": "EXP-child", "split_id": "heldout-molecules",
            "metric": "MRR@25", "value": 0.4, "comparison_kind": "diagnostic",
            "baseline_experiment_id": "EXP-base",
        }) + "\n"
    )
    events = [
        {
            "ref": "123", "experiment_id": "EXP-child",
            "status": "SubmissionStatus.PENDING", "public_score": None,
            "recorded_at": "2026-12-01T00:00:00Z",
            "file": "/private/path/submission.csv",
        },
        {
            "ref": "123", "experiment_id": "EXP-child",
            "status": "SubmissionStatus.COMPLETE", "public_score": 0.42,
            "recorded_at": "2026-12-01T01:00:00Z",
        },
        {
            "ref": "123", "experiment_id": "EXP-child",
            "status": "timeout", "public_score": None,
            "recorded_at": "2026-12-01T02:00:00Z",
        },
    ]
    (strategy / "lb-submissions.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in events)
    )
    (strategy / "experiment-provenance.jsonl").write_text(
        json.dumps({
            "experiment_id": "EXP-child", "parents": ["EXP-base"],
            "evidence": "strategy/experiments.md", "reproducibility": "partial",
        }) + "\n"
    )
    return root


def test_backfill_keeps_scored_submission_and_distinct_edge_types(tmp_path: Path) -> None:
    root = fixture_root(tmp_path)
    graph = history.build(root)
    assert graph["summary"]["experiments"] == 2
    assert graph["summary"]["unique_submissions"] == 1
    assert graph["summary"]["scored_submissions"] == 1
    assert {edge["kind"] for edge in graph["edges"]} == {"derived_from", "compared_to"}
    child = next(node for node in graph["nodes"] if node["id"] == "EXP-child")
    assert child["submissions"][0]["public_score"] == 0.42
    assert child["cv"][0]["split_id"] == "heldout-molecules"
    assert "/private/path" not in json.dumps(graph)
    page = history.markdown(graph)
    assert "| EXP-child | 1 | 1 | 0.420 | partial |" in page


def test_cycle_is_rejected(tmp_path: Path) -> None:
    root = fixture_root(tmp_path)
    with (root / "strategy" / "experiment-provenance.jsonl").open("a") as handle:
        handle.write(json.dumps({
            "experiment_id": "EXP-base", "parents": ["EXP-child"],
            "evidence": "manual review", "reproducibility": "unknown",
        }) + "\n")
    with pytest.raises(ValueError, match="cycle"):
        history.build(root)


def test_check_detects_stale_generated_graph(tmp_path: Path) -> None:
    root = fixture_root(tmp_path)
    history.run("build", root)
    history.run("check", root)
    with (root / "strategy" / "cv-results.jsonl").open("a") as handle:
        handle.write(json.dumps({
            "experiment_id": "EXP-new", "split_id": "heldout-molecules",
            "metric": "MRR@25", "value": 0.5,
        }) + "\n")
    with pytest.raises(ValueError, match="stale"):
        history.run("check", root)


def test_complete_provenance_requires_verified_fields(tmp_path: Path) -> None:
    root = fixture_root(tmp_path)
    (root / "strategy" / "experiment-provenance.jsonl").write_text(
        json.dumps({
            "experiment_id": "EXP-child", "parents": ["EXP-base"],
            "evidence": "strategy/experiments.md", "reproducibility": "complete",
            "source_commit": "a" * 40,
        }) + "\n"
    )
    with pytest.raises(ValueError, match="incomplete reproducibility"):
        history.build(root)


def test_absolute_artifact_reference_is_rejected(tmp_path: Path) -> None:
    root = fixture_root(tmp_path)
    (root / "strategy" / "experiment-provenance.jsonl").write_text(
        json.dumps({
            "experiment_id": "EXP-child", "parents": ["EXP-base"],
            "evidence": "strategy/experiments.md", "reproducibility": "partial",
            "artifact_ref": "/home/user/private/submission.csv",
        }) + "\n"
    )
    with pytest.raises(ValueError, match="absolute"):
        history.build(root)
