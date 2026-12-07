# Agent Instructions

このファイルは、エージェントが `agentic_kaggle` で作業するときの入口です。

## 目的

このリポジトリは、特定コンペに依存しない Kaggle 用 ADR 駆動開発プラットフォームです。
コンペ固有の事実、戦略、コード、評価は `competitions/<slug>/` に閉じ込めます。

## 作業開始時

1. `.agents/development-workflow.md` を読む。
2. `docs/adr/README.md` と関連 ADR を確認する。
3. 対象コンペの `competition.toml`、`strategy/current.md`、`strategy/experiments.md` を読む。
4. 公式情報、配布データ、再現済み結果、第三者情報を区別する。

対象コンペが未指定、または切り替わった場合は、古いコンペの前提を流用せず、コンペ名、
評価指標、提出形式、制約、利用可能データを先に確定します。

## コンペ別ポインター

- CASMI のユーザー提供イオン・中性損失表は、対象コンペの
  `data/reference/fragment-ions-neutral-losses/` に原本を保存する。
  [参照案内](competitions/enveda-casmi26-molecule-id-mass-spectra/docs/reference/fragment-ions-neutral-losses.md)
  と [ADR 0011](docs/adr/0011-casmi-fragment-reference-tables.md) に配置・ハッシュ・列・確度を記録する。
  既存CHNO表は `data/reference/chno-formula-mass/`。原本を変更せず、イオンと中性損失、
  整数質量ラベルと精密m/z、明示的構造と参考・未確定構造を区別する。
  CSV実体はGit管理外とし、正規化や計算結果は `data/derived/` に別保存する。
- BioHub の nnU-Net / temporal backbone A/B、EXP-0007 の評価・最終化手順:
  [`competitions/biohub-cell-tracking-during-development/docs/overview/backbone-ab.md`](competitions/biohub-cell-tracking-during-development/docs/overview/backbone-ab.md)
- CASMI の Discussion 調査は、対象コンペの `knowledge/` と ADR 0008 を参照する。
  一覧・取得済みと実読済みを区別し、本文と入れ子の返信を確認する。全件調査ではページ終端、
  スレッドと返信の欠落、取得後の更新を確認し、未確認部分を明記する。公式回答・参加者の
  自己報告・推測を区別し、出典、投稿時点、再現性、後続の訂正を記録する。
  保存済みスナップショットとレビュー記録の検証には、対象コンペの
  `src/discussion_audit.py` を使う。監査の成功は記録の整合性の検査であり、内容の正しさや
  実読を自動証明するものではない。
- CASMI 実験ダッシュボードは [`site-dashboard/dist/index.html`](competitions/enveda-casmi26-molecule-id-mass-spectra/site-dashboard/dist/index.html)、公開先は [一般公開サイト](https://casmi-2026-results.taichisss.chatgpt.site)。ユーザーの明示指示により、認証なしでスマートフォンからも閲覧できる公開範囲とする。実験結果や提出結果を更新したら、記録の正本を更新し、ダッシュボードを再生成して整合性を確認し、既存サイトへ再デプロイする。結果と未確定状態を混同せず、ローカル評価と Public LB の対象・精度の違いを記す。誰でも閲覧できるため、掲載データは集計に限定し、生データ・提出物・資格情報・個人情報を含めない。デプロイできない場合は、未反映であることと理由を明記する。詳細は [ADR 0009](docs/adr/0009-casmi-dashboard-maintenance.md) と対象コンペの `site-dashboard/` を参照する。

CASMI のCV・LB台帳を更新したら、実験グラフ生成コマンドを実行して
`strategy/experiment-graph.json` と `experiment-graph.md` を同期する。
実験の親は `strategy/experiment-provenance.jsonl` に根拠を付けて明示し、
スコアや文章から推測しない。今後の実験はソースcommit、設定・データ・成果物の版を
記録する。大きな成果物や秘密情報をGitへ入れない。
[ADR 0013](docs/adr/0013-casmi-git-experiment-history.md) を参照する。

```bash
uv run python competitions/enveda-casmi26-molecule-id-mass-spectra/src/experiment_history.py build
```

### CASMI ダッシュボード更新手順

1. `strategy/experiments.md`、`strategy/cv-results.jsonl`、`strategy/lb-submissions.jsonl` と `strategy/dashboard-curated.json` を実際の結果に合わせる。散布図に追加する仮説は curated に実験 ID・`split_id`・`submission_ref` と `local_mrr` または `local_cv_ref` を指定し、評価条件と根拠を確認する。
2. 対象コンペのディレクトリから次を実行して `site-dashboard/dist/history.json` と `history.js` を再生成する。入力の不足・不整合を推測で補わずに修正する。

   ```bash
   uv run python src/dashboard/refresh.py
   ```

3. 図の横軸がローカル、縦軸が Public LB であること、数値・件数・更新日時・検証条件・未確定状態を照合する。
4. Sites スキルの手順に従い、`site-dashboard/.openai/hosting.json` の `project_id` を再利用して `get_site` で既存サイトのアクセス範囲を確認する。ユーザーが明示的に公開を指示したため、`update_site_access` で `public` に変更し、変更後も `get_site` で確認する。以後の更新では、追加の指示がない限りこの公開範囲を維持する。`create_source_repository_write_credential` で一時認証情報を取得し、`site-workflow.mjs` に標準入力で渡してソースを commit・push し、同じ commit からアーカイブを作る。資格情報は出力・保存しない。
5. 公開サイトでは、push 済みの commit SHA と同じ内容のアーカイブを使って `save_site_version`、続いて `deploy_site_version` を呼ぶ。非終端状態なら `get_deployment_status` で最終結果を確認する。保存後に失敗した場合は返された version ID を保持し、同じ版のデプロイを再試行する。成功を確認できなければ未反映と明記する。アクセス設定の再変更はユーザーの明示指示に限る。

## 必須ルール

- Python の環境構築と実行には `uv` を使う。
- 継続的な設計判断は `docs/adr/` に記録する。
- コンペ固有資産をプラットフォーム本体の `src/agentic_kaggle/` に入れない。
- 生データ、モデル重み、予測、提出物、API key、`kaggle.json`、`.env` をコミットしない。
- Notebook は探索用とし、再利用処理は対象コンペの `src/` へ移す。
- 実験には設定、seed、fold、データ版、commit、CV/LB、解釈、次の行動を残す。
- 長時間学習の前に小さいデータで入出力と評価経路を確認する。
- TRUST-LB 運用では重いローカル評価を必須にせず、明示された場合だけ `kaggle-lb submit` で
  提出し、取得した score を台帳へ記録する。
- 大きな変更より、小さく検証可能な変更を優先する。

## ADR が必要な変更

次の変更は原則として ADR を追加または置換します。

- リポジトリ全体または複数コンペへ影響する構成・依存・データ境界
- CV、評価、実験記録、提出検証の標準契約
- エージェントの継続的な作業ルールやハーネス判定
- 既存 Accepted ADR と異なる方針

単純なバグ修正、局所リファクタ、既存 ADR の実装だけなら新規 ADR は不要です。

## 検証

```bash
uv run ruff check .
uv run harness_check
uv run pytest
```

上記はプラットフォームの軽量検証です。コンペごとのフル CV や長時間テストは標準ゲートに
含めません。

実行していない検証を成功と記載しません。PR の作成・更新前は
`.agents/pull-request-guidelines.md` を確認します。
