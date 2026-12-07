# ADR 0011: CASMIのイオン・中性損失参照表を原本と由来を保持して配置する

- Status: Accepted
- Date: 2026-11-18
- Decision owners: Maintainers（ユーザーの配置・参照整備指示に基づく）
- Supersedes: None
- Superseded by: None

## Context

ユーザーから `fragment_ions_B.csv` と `neutral_losses_C.csv` が提供された。既存CHNO組成質量表と併用し、スペクトルのピーク、候補構造、脱離の解釈に参照できるようにする。質量ごとの複数候補、参考構造、構造未確定、母核と質量ラベルの違いが含まれるため、確定した測定値として扱わず原本と意味を保持する必要がある。

## Decision

1. CSV原本を対象コンペの `data/reference/fragment-ions-neutral-losses/` にバイト単位で変更せず保存する。既存の `data/reference/chno-formula-mass/` と並列に配置する。
2. CSV実体は既存のデータ境界に従いGit管理外とし、[参照案内](../../competitions/enveda-casmi26-molecule-id-mass-spectra/docs/reference/fragment-ions-neutral-losses.md)をGit管理する。案内にファイル名、配置、提供日、SHA-256、列、行数、確度、欠損、利用上の制約を記録する。
3. `AGENTS.md` とADR索引から案内する。以後のエージェントはこの案内を入口にし、イオンと中性損失を区別し、整数質量ラベルを高分解能実測m/zとみなさない。
4. 正規化・精密質量計算・SMILES検証は原本を書き換えず派生データとして保存する。未確定の電荷や構造を補完した場合は仮定を残す。未掲載の候補を化学的に不可能とは判断しない。
5. 今回の変更範囲は配置と参照整備。学習・再順位付け・提出への組み込みや精度改善は別実験とする。

代替案のDownloadsへの参照のみでは環境依存で見つけにくく、CSVを直接編集して正規化すると注記と由来を失うため採用しない。

## Consequences

エージェントと実験コードが同じ原本版を特定できる。CSV本体はGit cloneだけでは復元されないため、別途配置してハッシュを確認する。化学的妥当性・元書籍の測定方式・現行MS/MSへの有効性は、この配置と件数確認では保証されない。

## Validation

提供元と保存先のSHA-256を比較し一致を確認した。Bは200行・13,500バイト、Cは119行・6,530バイト、共通8列。両表の質量ラベルと候補番号の複合キー重複は0件。SMILES・組成の空欄はそれぞれB 51件、C 20件。参照リンクとGit管理外の境界を確認する。モデルや実行コードの変更はなく、精度評価は実施していない。

2026-11-18確認結果：案内・ADR・ローカルREADMEの相対リンクが解決し、CSV2件は `git check-ignore` の対象だった。`git diff --check` と `uv run harness_check` は成功した。リポジトリ全体の `uv run ruff check .` は今回変更していないPythonコードの66件の指摘で失敗、`uv run pytest` は `torch`・`pandas`・`blosc2` 等の依存不足による16件の収集エラーで中断した。今回の変更はCSV配置と文書のみで、これらの既存コードや環境は変更していない。
