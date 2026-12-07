# ADR 0012: CASMI Frontier の天然物診断と固定 Notebook の変更境界

- Status: Proposed
- Date: 2026-11-30
- Decision owners: Maintainers
- Supersedes: None
- Superseded by: None

## Context

ユーザー指定の公開0.512 Notebookを5条件でローカル実装・ステージングする。
0.512 は第三者の報告値であり今回の再現値ではない。公式 train の raw inchikey14 は
公式指標と同一ではなく、NP検証では正規化キーによる構造除外が必要。

## Decision

本タスクの明示指示に基づく暫定実装。コンペ固有コードは対象 src/frontier_0512 に置く。
固定 Notebook と metadata の SHA-256 を検証し、既存ソースは Git 管理外に置く。
control は全元セルの実行コードを保持し、観測セルと最終監査のみ追加する。
5条件を独立に変更し、全セル・埋込 VT モジュールをコンパイルする。

APRIOR は enveda-np-examples の全正規化キーを enveda-180 学習から除外し、実在の
同式異性体ペアを評価する。対称に正解1位・正解2位を置いた校正値を最終MRRと混同しない。
PS は NP クエリ全構造と enveda-180 全構造を参照から除き、明示的な1反応で結ばれた
実測構造の検索を評価する。校正に使用したパネルは独立な最終評価ではない。

control の候補・順位を保持した比較、library/各段の首位変更保護、候補の対応付け、
入力欠落時の保守的挙動をテストする。実行監査は mounted source inventory を残すが、
データセットの学習由来・コンペ適合性が証明されたとは扱わない。

このタスクでは Kaggle push/submit を実行しない。remote driver は手動起動し、提出は
--submit 指定時だけ可能。中断した push/submit を自動的に再試行せず二重操作を避ける。

## Consequences

NP分布で校正できるが、218構造の同式ペアと38構造のアナログ診断には選択バイアスがある。
全パイプライン・GPU動作・Public LBは未検証。第三者の重みと外部データが残るため、
100%自前再現の clean な第2提出はこの suite と別に構築する必要がある。

## Validation

[実装と再現手順](../../competitions/enveda-casmi26-molecule-id-mass-spectra/src/frontier_0512/README.md)、
[集計と限界](../../competitions/enveda-casmi26-molecule-id-mass-spectra/docs/frontier-0512-20261130.md)。
指定の local validator、5 notebook build、ruff、harness、専用 pytest を実行する。
