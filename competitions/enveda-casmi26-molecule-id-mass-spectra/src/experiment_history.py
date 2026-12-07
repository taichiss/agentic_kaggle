"""Build a deterministic, Git-safe experiment DAG from the CASMI ledgers."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STRATEGY = ROOT / "strategy"
INPUTS = (
    "cv-results.jsonl",
    "lb-submissions.jsonl",
    "experiments.md",
    "experiment-provenance.jsonl",
)
EXPERIMENT_ID = re.compile(r"EXP-[A-Za-z0-9_-]+\Z")
HEX_SHA = re.compile(r"[0-9a-f]{64}\Z")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonl(path: Path) -> list[dict]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name}:{number}: invalid JSON") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path.name}:{number}: expected an object")
        rows.append(row)
    return rows


def valid_id(value: object, where: str) -> str:
    if not isinstance(value, str) or not EXPERIMENT_ID.fullmatch(value):
        raise ValueError(f"{where}: invalid experiment ID {value!r}")
    return value


def safe_reference(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: missing reference")
    if (
        value.startswith(("/", "\\", "file:"))
        or re.match(r"^[A-Za-z]:", value)
        or ".." in value.replace("\\", "/").split("/")
    ):
        raise ValueError(f"{where}: local absolute or traversal reference")
    if "://" in value and not value.startswith(("https://", "kaggle://")):
        raise ValueError(f"{where}: unsupported reference scheme")
    return value


def finite_score(value: object, where: str) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"{where}: invalid score")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where}: invalid score") from exc
    if not math.isfinite(result):
        raise ValueError(f"{where}: non-finite score")
    return result


def timestamp(value: object) -> float:
    if not value:
        return float("-inf")
    if not isinstance(value, str):
        raise ValueError("recorded_at must be a string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"invalid recorded_at: {value!r}") from exc
    return parsed.replace(tzinfo=UTC).timestamp() if parsed.tzinfo is None else parsed.timestamp()


def deduplicate_submissions(rows: list[dict]) -> list[dict]:
    latest: dict[str, tuple[tuple[bool, float, int], dict]] = {}
    for number, row in enumerate(rows, 1):
        ref = str(row.get("ref") or "")
        if not ref:
            raise ValueError(f"submission row {number}: missing ref")
        experiment_id = valid_id(row.get("experiment_id"), f"submission {ref}")
        public_score = finite_score(row.get("public_score"), f"submission {ref}")
        old = latest.get(ref)
        if old and old[1]["experiment_id"] != experiment_id:
            raise ValueError(f"submission {ref}: conflicting experiment IDs")
        safe = {
            "ref": ref,
            "experiment_id": experiment_id,
            "status": str(row.get("status") or "unknown"),
            "public_score": public_score,
            "kernel": row.get("kernel"),
            "kernel_version": row.get("kernel_version"),
        }
        rank = (public_score is not None, timestamp(row.get("recorded_at")), number)
        if old is None or rank > old[0]:
            latest[ref] = rank, safe
    return sorted((value[1] for value in latest.values()), key=lambda row: row["ref"])


def validate_provenance(rows: list[dict], root: Path) -> dict[str, dict]:
    result = {}
    for number, row in enumerate(rows, 1):
        where = f"experiment-provenance.jsonl:{number}"
        experiment_id = valid_id(row.get("experiment_id"), where)
        if experiment_id in result:
            raise ValueError(f"{where}: duplicate experiment ID {experiment_id}")
        parents = row.get("parents", [])
        if not isinstance(parents, list) or len(parents) != len(set(parents)):
            raise ValueError(f"{where}: parents must be a unique list")
        for parent in parents:
            valid_id(parent, where)
            if parent == experiment_id:
                raise ValueError(f"{where}: self-parent")
        evidence = safe_reference(row.get("evidence"), f"{where} evidence")
        artifact_ref = row.get("artifact_ref")
        if artifact_ref is not None:
            safe_reference(artifact_ref, f"{where} artifact_ref")
        reproducibility = row.get("reproducibility")
        if reproducibility not in {"complete", "partial", "unknown"}:
            raise ValueError(f"{where}: invalid reproducibility")
        commit = row.get("source_commit")
        if commit is not None and (
            not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{7,40}", commit)
        ):
            raise ValueError(f"{where}: invalid source_commit")
        config_path = row.get("config_path")
        config_sha = row.get("config_sha256")
        if config_path is not None:
            if not isinstance(config_path, str):
                raise ValueError(f"{where}: invalid config_path")
            relative = Path(config_path)
            if (
                relative.is_absolute() or not relative.parts
                or ".." in relative.parts or relative.parts[0] != "configs"
            ):
                raise ValueError(f"{where}: config_path must be within configs/")
            target = root / relative
            if not target.is_file() or digest(target) != config_sha:
                raise ValueError(f"{where}: config hash or file mismatch")
        elif config_sha is not None:
            raise ValueError(f"{where}: config_sha256 without config_path")
        for key in ("config_sha256", "artifact_sha256"):
            value = row.get(key)
            if value is not None and (not isinstance(value, str) or not HEX_SHA.fullmatch(value)):
                raise ValueError(f"{where}: invalid {key}")
        if reproducibility == "complete":
            required = (
                "source_commit", "config_path", "config_sha256", "data_version",
                "split_id", "seed", "artifact_ref", "artifact_sha256",
            )
            if any(row.get(key) is None for key in required) or len(commit or "") != 40:
                raise ValueError(f"{where}: incomplete reproducibility evidence")
            resolved = subprocess.run(
                ["git", "-C", str(root), "cat-file", "-e", f"{commit}^{{commit}}"],
                capture_output=True, check=False,
            )
            if resolved.returncode:
                raise ValueError(f"{where}: source_commit is not available in Git")
            repo_root = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
                capture_output=True, text=True, check=True,
            ).stdout.strip()
            git_path = (root / config_path).relative_to(repo_root).as_posix()
            committed_config = subprocess.run(
                ["git", "-C", str(root), "show", f"{commit}:{git_path}"],
                capture_output=True, check=False,
            )
            if (
                committed_config.returncode
                or hashlib.sha256(committed_config.stdout).hexdigest() != config_sha
            ):
                raise ValueError(f"{where}: config is not present at source_commit")
        row["evidence"] = evidence
        result[experiment_id] = row
    return result


def check_cycles(edges: list[dict]) -> None:
    children: dict[str, set[str]] = defaultdict(set)
    for edge in edges:
        if edge["kind"] == "derived_from":
            children[edge["from"]].add(edge["to"])
    visiting: set[str] = set()
    finished: set[str] = set()

    def visit(node: str) -> None:
        if node in visiting:
            raise ValueError(f"experiment graph contains a cycle at {node}")
        if node in finished:
            return
        visiting.add(node)
        for child in sorted(children[node]):
            visit(child)
        visiting.remove(node)
        finished.add(node)

    for node in sorted(children):
        visit(node)


def build(root: Path = ROOT) -> dict:
    strategy = root / "strategy"
    source = {name: digest(strategy / name) for name in INPUTS}
    cv = jsonl(strategy / "cv-results.jsonl")
    submissions = deduplicate_submissions(jsonl(strategy / "lb-submissions.jsonl"))
    documented = set(re.findall(r"EXP-[A-Za-z0-9_-]+", (strategy / "experiments.md").read_text()))
    provenance = validate_provenance(jsonl(strategy / "experiment-provenance.jsonl"), root)
    ids = set(documented) | set(provenance)
    cv_by_id: dict[str, list[dict]] = defaultdict(list)
    submission_by_id: dict[str, list[dict]] = defaultdict(list)
    edges: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for number, row in enumerate(cv, 1):
        experiment_id = valid_id(row.get("experiment_id"), f"CV row {number}")
        ids.add(experiment_id)
        split_id, metric = row.get("split_id"), row.get("metric")
        if (
            not isinstance(split_id, str) or not split_id
            or not isinstance(metric, str) or not metric
        ):
            raise ValueError(f"CV row {number}: missing split or metric")
        cv_by_id[experiment_id].append({
            "split_id": split_id,
            "metric": metric,
            "value": finite_score(row.get("value"), f"CV row {number}"),
            "comparison_kind": row.get("comparison_kind"),
        })
        baseline = row.get("baseline_experiment_id")
        if baseline:
            parent = valid_id(baseline, f"CV row {number}")
            ids.add(parent)
            edges[(parent, experiment_id, "compared_to")].add(
                f"strategy/cv-results.jsonl:{number}"
            )
    for submission in submissions:
        ids.add(submission["experiment_id"])
        submission_by_id[submission["experiment_id"]].append({
            key: submission[key] for key in (
                "ref", "status", "public_score", "kernel", "kernel_version"
            )
        })
    for experiment_id, row in provenance.items():
        for parent in row.get("parents", []):
            ids.add(parent)
            edges[(parent, experiment_id, "derived_from")].add(row["evidence"])
    graph_edges = [
        {"from": parent, "to": child, "kind": kind, "evidence": sorted(evidence)}
        for (parent, child, kind), evidence in sorted(edges.items())
    ]
    check_cycles(graph_edges)
    nodes = []
    for experiment_id in sorted(ids):
        record = provenance.get(experiment_id, {})
        nodes.append({
            "id": experiment_id,
            "documented": experiment_id in documented,
            "cv": cv_by_id[experiment_id],
            "submissions": submission_by_id[experiment_id],
            "reproducibility": record.get("reproducibility", "unknown"),
            "source_commit": record.get("source_commit"),
            "config_path": record.get("config_path"),
            "config_sha256": record.get("config_sha256"),
            "data_version": record.get("data_version"),
            "split_id": record.get("split_id"),
            "seed": record.get("seed"),
            "artifact_ref": record.get("artifact_ref"),
            "artifact_sha256": record.get("artifact_sha256"),
        })
    return {
        "schema_version": 1,
        "competition": root.name,
        "source_sha256": source,
        "summary": {
            "experiments": len(nodes),
            "cv_rows": len(cv),
            "submission_events": len(jsonl(strategy / "lb-submissions.jsonl")),
            "unique_submissions": len(submissions),
            "scored_submissions": sum(row["public_score"] is not None for row in submissions),
            "explicit_lineage_edges": sum(edge["kind"] == "derived_from" for edge in graph_edges),
            "comparison_edges": sum(edge["kind"] == "compared_to" for edge in graph_edges),
        },
        "nodes": nodes,
        "edges": graph_edges,
    }


def markdown(graph: dict) -> str:
    summary = graph["summary"]
    lines = [
        "# CASMI experiment history", "",
        "Generated from the versioned strategy ledgers. "
        "See [machine-readable graph](experiment-graph.json).",
        "Only explicit provenance creates a derivation edge. "
        "CV baselines create comparison edges.", "",
        f"- Experiments: {summary['experiments']}",
        f"- CV rows: {summary['cv_rows']}",
        f"- Kaggle submissions: {summary['unique_submissions']} "
        f"({summary['scored_submissions']} scored)",
        f"- Derivation edges: {summary['explicit_lineage_edges']}",
        f"- Comparison edges: {summary['comparison_edges']}", "",
        "## Evidence-backed relationships", "", "```mermaid", "flowchart LR",
    ]
    connected = {edge["from"] for edge in graph["edges"]} | {
        edge["to"] for edge in graph["edges"]
    }
    node_names = {name: f"n{index}" for index, name in enumerate(sorted(connected))}
    for name, alias in node_names.items():
        lines.append(f'  {alias}["{name}"]')
    for edge in graph["edges"]:
        left, right = node_names[edge["from"]], node_names[edge["to"]]
        arrow = "-->|derived from|" if edge["kind"] == "derived_from" else "-. compared to .->"
        lines.append(f"  {left} {arrow} {right}")
    lines.extend(["```", "", "Unlinked experiments remain in the JSON index with unknown lineage.",
                  "Scores from different CV splits are not combined.", ""])
    lines.extend([
        "## All experiments", "",
        "| Experiment ID | CV rows | Kaggle submissions | Best observed Public LB | Provenance |",
        "| --- | ---: | ---: | ---: | --- |",
    ])
    for node in graph["nodes"]:
        scores = [
            row["public_score"] for row in node["submissions"]
            if row["public_score"] is not None
        ]
        best = f"{max(scores):.3f}" if scores else "—"
        lines.append(
            f"| {node['id']} | {len(node['cv'])} | {len(node['submissions'])} "
            f"| {best} | {node['reproducibility']} |"
        )
    lines.append("")
    return "\n".join(lines)


def run(command: str, root: Path = ROOT) -> dict:
    graph = build(root)
    outputs = {
        root / "strategy" / "experiment-graph.json": json.dumps(
            graph, ensure_ascii=False, indent=2
        ) + "\n",
        root / "strategy" / "experiment-graph.md": markdown(graph),
    }
    for path, expected in outputs.items():
        if command == "check":
            if not path.is_file() or path.read_text(encoding="utf-8") != expected:
                raise ValueError(f"{path.name}: missing or stale; run build")
        else:
            path.write_text(expected, encoding="utf-8")
    return graph["summary"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "check"))
    args = parser.parse_args()
    print(json.dumps(run(args.command), ensure_ascii=False))


if __name__ == "__main__":
    main()
