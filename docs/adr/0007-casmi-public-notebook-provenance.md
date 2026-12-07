# ADR 0007: CASMI 公開ノートブックを出典と版に紐付けて比較する

- Status: Proposed
- Date: 2026-10-30
- Decision owners: Maintainers
- Supersedes: None
- Superseded by: None

## Context

CASMI のスペクトル類似検索には、前駆体質量で候補を絞ってから、ピーク同士の類似性を使って
候補分子を順位付けする公開実装がある。ピークの前処理、類似度、複数スペクトルの集約が異なるため、
出典と実際に取得した版を明らかにしたうえで比較する必要がある。

第三者が公開する結果・手法の説明と、このリポジトリで再現・評価した結果を分ける。Kaggle や
GitHub 上の公開は、コードの再配布やコンペでの使用を自動的に許諾することを意味しない。

## Decision

- 比較対象の公開ノートブックは、取得元 URL、所有者・名前、取得時刻、版、取得方法、ファイルの
  SHA-256、ライセンスとその確認状況を記録する。時刻・版・ライセンスが確認できない場合は不明とし、取得日など判明している精度で記録する。
- 取得した第三者 Notebook の実体はコンペの `data/` 配下に保存し、Git に含めない。参照情報は
  本 ADR と取得記録に残す。再配布や翻案については個別ライセンスとコンペのルールを確認する。
- 第三者の説明をローカル再現済みの事実と混同しない。実行・再評価時はデータ版、分割、処理、
  指標と結果を記録し、[ADR 0003](0003-reproducible-experiment-contract.md) と
  [ADR 0005](0005-casmi-cross-library-validation.md) の評価方針を参照する。
- Notebook と関係する GitHub リポジトリは別の成果物として記録する。同じ作者・手法でも、取得版が
  同一コードであることは検証なしに仮定しない。

## 比較対象と出典

下表は先行調査の参照先であり、第三者による実装・説明である。評価値の比較は、実際に同じ条件で
動かすまではできない。

| 出典 | 先行調査で確認した方法 | 区分 |
| --- | --- | --- |
| [ektarr: Baseline Enveda CASMI 2026](https://www.kaggle.com/code/ektarr/baseline-enveda-casmi-2026) | フラグメントと中性損失を利用するスペクトル検索。実装を元にしたローカル評価は別途記録 | Kaggle Notebook |
| [hitarthjain0: Spectral Retrieval Floor](https://www.kaggle.com/code/hitarthjain0/spectral-retrieval-floor) | 前駆体の一致とスペクトルのコサイン類似度を用いる | Kaggle Notebook、原文を取得 |
| [giaok246: Mass-filtered spectrum search baseline](https://www.kaggle.com/code/giaok246/casmi-2026-mass-filtered-spectrum-search-baseline) | 質量で絞り込み、ビン化したスペクトルのコサイン類似度を用いる | Kaggle 版は取得時 403。関連する GitHub Notebook を別途取得し、同一性は未確認 |
| [ibnmarzuk/casmi26-molecule-id](https://github.com/ibnmarzuk/casmi26-molecule-id) | modified cosine と spectral entropy similarity を組み合わせる検索。GitHub の Kaggle 用実装 | GitHub ソース。Kaggle Notebook とは別物 |

各ファイルの取得状況、版、検証可能なハッシュとライセンスは [公開 Notebook 取得台帳](../../competitions/enveda-casmi26-molecule-id-mass-spectra/docs/kernel/public-notebooks-manifest.md) を正本とする。取得不能なものも失敗として記録する。

2026-10-30 の公開一覧については、[取得条件と再現手順](../../competitions/enveda-casmi26-molecule-id-mass-spectra/src/public_notebooks/README.md) と、Git 管理外の
[全件一覧・スコア・取得状況](../../competitions/enveda-casmi26-molecule-id-mass-spectra/data/derived/public-notebooks/notebook-inventory.csv) を参照する。
一覧上の過去最高 Public Score を、ダウンロードした版の得点とみなさない。

## Alternatives Considered

- **URL だけ保存する**: 本文や版が変わった場合に、検討時点の実装を再確認しにくい。
- **Notebook 実体を無条件に Git へ追加する**: 再配布上の権利が不明な場合があり、採用しない。
- **公開スコアのみで比較する**: データ・推論条件などが一致するとは限らず、実装ごとの効果を
  判断できない。

## Consequences

取得時のコードと出典・権利情報を追跡し、比較や再現の起点を残せる。Git 管理外の実体は別の環境へ
自動配布されないため、再取得や保管方法が必要になる。公開手法の取得自体は動作や性能の再現を
保証しない。

## Validation

- 取得記録について各ファイルの存在と SHA-256 を確認する。URL、版、ライセンスは確認できた根拠を
  記録し、未確認は未確認とする。
- 実験に採用するときは、構造の重複や検索ライブラリの構成を明示し、第三者の報告と分けて
  ローカル指標を実験台帳に記録する。
