# GitHubで追う実験履歴

[ADR 0013](../../../docs/adr/0013-casmi-git-experiment-history.md) に従い、既存のCV・LB台帳を正本にして [実験グラフ](../strategy/experiment-graph.md) を生成する。GitHubのグラフは時点付きの索引であり、生データやモデル重みは含まない。

## 台帳を更新した後

リポジトリルートで実行する。

```bash
uv run python competitions/enveda-casmi26-molecule-id-mass-spectra/src/experiment_history.py build
uv run python competitions/enveda-casmi26-molecule-id-mass-spectra/src/experiment_history.py check
```

`build` はCVの全分割を保持し、LBの同一提出IDを完了したスコア優先で集約する。`check` は入力が変わった後に生成物が古ければ失敗する。CIも `check` を実行する。

## 新しい実験の来歴

`strategy/experiment-provenance.jsonl` に実験IDをキーとするJSONを一行追加する。親がない実験は `parents: []` とする。複数モデルの組合せは複数親を明示する。`evidence` には人が確認できる資料の相対参照を書く。`reproducibility` は `unknown`、`partial`、`complete` のいずれかにする。

`complete` とするには以下がすべて必要。

- 40桁のGit `source_commit`。このリポジトリから参照可能なコミット。
- `configs/` 内の `config_path` と実ファイルに一致する `config_sha256`。
- `data_version`、`split_id`、`seed`。
- Git管理外の成果物を指す `artifact_ref` と `artifact_sha256`。

各結果の `experiment_id` はCV・LB台帳にも同じ文字列を使用する。公開ノートブックはKernel IDと版、提出はKaggleの提出IDをLB台帳に残す。既存の過去実験で証拠が欠けているものは `unknown` または `partial` のままにする。

## GitHubへ反映する範囲

作業ツリーには他の作業が混在するため、`git add -A` で全ファイルを追加しない。実験ごとにコード、設定、台帳、provenance、生成グラフ、必要な文書を選んでステージする。`data/`、重み、予測、提出CSV、資格情報は追加しない。変更の根拠とCIの結果を確認してからブランチへpushする。

ResearchForgeを将来実験実行器として使う場合も、この台帳を正本として維持する。ResearchForgeのローカルSQLiteをGitHub上の唯一の履歴にしない。
