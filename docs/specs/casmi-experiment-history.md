# Spec: CASMI experiment history on GitHub

## Objective

Preserve existing CASMI CV, submission and experiment records in GitHub, and build a deterministic, evidence-backed graph. Existing strategy ledgers remain authoritative. The graph is a derived index and cannot invent parent relationships or claim reproducibility from a leaderboard score.

## Commands

- Generate: `uv run python competitions/enveda-casmi26-molecule-id-mass-spectra/src/experiment_history.py build`
- Check: `uv run python competitions/enveda-casmi26-molecule-id-mass-spectra/src/experiment_history.py check`
- Tests: `uv run pytest competitions/enveda-casmi26-molecule-id-mass-spectra/tests/test_experiment_history.py`

## Project structure

- `strategy/cv-results.jsonl`, `lb-submissions.jsonl`, `experiments.md`: existing source ledgers.
- `strategy/experiment-provenance.jsonl`: explicit historical lineage and future provenance, with an evidence reference.
- `strategy/experiment-graph.json` and `strategy/experiment-graph.md`: generated, Git-tracked index.
- `src/experiment_history.py`: read-only importer, validator and generator.
- `tests/test_experiment_history.py`: synthetic ledger and cycle/staleness tests.

## Contract

Each graph node is an `experiment_id` seen in a source ledger or provenance file. CV rows keep split ID, metric, value and comparison type. Submission events are deduplicated by Kaggle reference, preferring a scored event over pending events. Each edge is labelled `derived_from` for explicit provenance or `compared_to` for a CV baseline ID. Edges never come from score order or free-text interpretation. The graph excludes submission file paths, raw artifacts, model weights and private scores. Unknown code and data provenance remain unknown.

Future provenance entries may add explicit parents, a commit, config path/hash, data version, split, seed and artifact reference/hash. A `complete` reproducibility claim requires those fields and a real source commit and config hash; a historical `partial` claim does not. The importer rejects malformed IDs, cycles, conflicting submission IDs, duplicate provenance entries and stale generated files.

## Testing

Use fixtures with multiple CV splits, repeated pending/complete submissions, explicit parent and comparison links, missing parent nodes, malformed input and cycles. Validate the real CASMI ledgers. Run the existing repository checks where dependencies permit.

## Boundaries

Preserve ADR 0003 and the current submission path. Do not install ResearchForge into the development branch or overwrite its ledgers. Do not commit data, model weights, submission CSVs, private file paths or credentials. Stage only selected source and ledger files from the current dirty worktree.

## Acceptance

The graph includes all historical CV and LB IDs; repeated status events yield one submission each. A known A+M1 lineage is visible with citations. A new provenance record can be added without changing old rows. GitHub receives a feature branch with source, ledgers, generated graph and documentation. CI verifies that the graph matches its inputs.
