# ADR 0013: CASMIの実験履歴をGitで追跡する

- Status: Accepted
- Date: 2026-12-07
- Decision owners: Maintainers
- Supersedes: None
- Superseded by: None

## Context

ADR 0003 は設定・実験台帳・成果物ハッシュを記録する。CASMIではCVとLBの台帳が蓄積された一方、実験の親子関係は文章中にあることが多く、GitHub上で追いにくい。作業ツリーには未追跡のコードや設定が多数あり、過去のスコアだけから実験間の因果関係や再現性を判定できない。

ResearchForgeはGit worktreeで変更を分離するが、実験DBはローカルに保存される。既存CASMI台帳を直接取り込む標準機能は確認できなかった。

## Decision

- CASMIの既存 `strategy/experiments.md`、`cv-results.jsonl`、`lb-submissions.jsonl` を正本として維持する。
- `strategy/experiment-provenance.jsonl` に根拠を伴う親実験と、今後の実験のソース・設定・データ・成果物の版を記録する。
- `src/experiment_history.py` が上記を読み、Git管理する `experiment-graph.json` とGitHubで閲覧できる `experiment-graph.md` を生成する。
- 親子関係は明示的provenanceのみで作る。CVの `baseline_experiment_id` は比較関係として別の辺にする。スコア順や文章の推測から辺を増やさない。
- Kaggleの同一提出IDに対する保留・完了イベントは1提出に集約し、完了したスコアを優先する。
- 出力にはローカル提出ファイルパス、private score、生データ、重みを含めない。成果物はADR 0003どおりGit管理外に置き、参照とSHAを残す。
- CIでグラフと台帳の一致を確認する。ResearchForge自体はこの正本を置き換えず、必要な場合に別ワークスペースで実験実行器として試す。

## Alternatives Considered

- ResearchForgeのSQLite DBを正本にする: 既存のJSONL/Markdown台帳を直接読み込まず、履歴を二重管理するため採用しない。
- すべての実験に親を推定して付ける: 比較対象と派生元を混同するため採用しない。
- 重み・提出CSVをGitHubに入れる: 容量とデータ境界に反するため採用しない。

## Consequences

GitHub上で実験ID、CV条件、提出結果と明示的な派生関係を確認できる。過去にソースcommitやデータ版が欠ける実験は再現性を `unknown` または `partial` と表示する。新規実験ではprovenanceを記録し、コード・設定・台帳・生成グラフを選別してGitに追加する。過去の未追跡ファイルを一括追加しない。

## Validation

- 小さな合成台帳で、複数CV分割、提出状態の重複、比較/派生の区別、循環検出と生成物の鮮度をテストする。
- 実CASMI台帳でグラフを生成し、提出件数・スコア件数と既存台帳を照合する。
- CIで `experiment_history.py check` を実行する。
