# Architecture Decision Records

このディレクトリは、プラットフォーム全体または複数の実装へ影響する継続的な設計判断の
正本です。ADR は `NNNN-kebab-case-title.md` の連番で追加します。

## Index

| ADR | Status | Decision |
| --- | --- | --- |
| [0001](0001-adr-driven-agent-development.md) | Accepted | ADR と実行可能ハーネスを開発の中心にする |
| [0002](0002-competition-isolated-workspaces.md) | Accepted | コンペ固有資産を独立ワークスペースへ分離する |
| [0003](0003-reproducible-experiment-contract.md) | Accepted | 実験を設定・証拠・判断の単位で記録する |
| [0004](0004-trust-leaderboard-workflow.md) | Accepted | 軽量検証後に Leaderboard を主フィードバックとして使う |
| [0005](0005-casmi-cross-library-validation.md) | Proposed | CASMI のライブラリ間重複を考慮して検証する |
| [0006](0006-casmi-source-metadata.md) | Proposed | CASMI 元データの測定メタデータを出典と測定単位で扱う |
| [0007](0007-casmi-public-notebook-provenance.md) | Proposed | CASMI 公開ノートブックを出典と版に紐付けて比較する |
| [0008](0008-casmi-discussion-evidence-coverage.md) | Proposed | CASMI Discussion の取得と実読を分け、欠落と更新を監査する |
| [0009](0009-casmi-dashboard-maintenance.md) | Proposed | CASMI の実験ダッシュボードを台帳と同期して更新する |
| [0010](0010-casmi-external-spectrum-pretraining.md) | Proposed | CASMI 外部MS/MS事前学習の検証分子除外と重複判定を定める |
| [0011](0011-casmi-fragment-reference-tables.md) | Accepted | CASMI イオン・中性損失参照表の原本・由来・確度を保持する |
| [0012](0012-casmi-frontier-np-validation.md) | Proposed | CASMI Frontier の固定ソース境界と天然物診断を記録する |
| [0013](0013-casmi-git-experiment-history.md) | Accepted | CASMIの実験台帳から根拠付きDAGを生成しGitで追跡する |

## ADR Template

```markdown
# ADR NNNN: Title

- Status: Proposed
- Date: YYYY-MM-DD
- Decision owners: Maintainers
- Supersedes: None
- Superseded by: None

## Context

何が問題で、どの制約と選択肢があるか。

## Decision

何を選び、何を選ばなかったか。

## Consequences

利点、欠点、移行、対象外。

## Validation

決定が守られていることを、テスト・ハーネス・評価・運用でどう確認するか。
```

Accepted ADR の決定を変更する場合は本文の履歴を書き換えず、新しい ADR を追加して
`Supersedes` / `Superseded by` を更新します。
