# ResearchForge型の実験管理をCASMIリポジトリに適用するための監査

- 調査日: 2026-12-07 JST
- 対象: `/home/dev/Biohub/CASMI2026`、GitHub `taichiss/agentic_kaggle` の `competition/casmi-2026` ブランチ
- ResearchForge参照: https://github.com/forger-labs-hq/researchforge の `d3a5e2b46e6178a0e8f5e4eb48f181b1201468eb`
- 元のDiscussion: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/760105
- 状態: 適用可否の監査。ResearchForge本体の導入・過去実験の移植・新規自動実験はまだ行っていない。

## 結論

既存の `strategy/experiments.md`、`cv-results.jsonl`、`lb-submissions.jsonl` と `configs/` を正本として、実験間の関係をDAGで可視化しGitHubに保存することは可能。ただしResearchForgeをインストールするだけでは既存ログは取り込まれない。ResearchForgeのKaggle履歴は `.overnight_<slug>/experiment_log.db`、リポジトリ実験は `.researchforge/researchforge.db` に保存される。Git worktreeはコード変更を隔離するが、このDBはGitHubに自動保存されない。既存の `kaggle merge-history` はResearchForge自身のrepo DBからKaggle DBへの転記であり、CASMIのJSONL台帳を直接取り込む機能ではない。

## 現状の証拠

| 観点 | 2026-12-07の確認結果 | 影響 |
| --- | --- | --- |
| CV | 271行、117実験ID。267行に `metrics_sha256`、各CV行に `commit` フィールドはなし。CV実験IDのうち70件は `experiments.md` にID表記がない | 評価結果は多いがコード版への自動結合はできない |
| LB | 219イベント、提出IDで集約すると83件、うち80件にPublic Score。LB実験IDのうち41件は `experiments.md` にID表記がない | 提出ID・Kernel版・一部ファイルハッシュから時系列を復元できる |
| 実験メモ | `experiments.md` に77個の実験ID表記、設定・seed・データ版を記す行が多い | 人が確認する出典。親子関係は機械可読とは限らない |
| 設定 | `configs/` は16ファイル、うち12ファイルがGit未追跡 | 古いGit commitだけから実験を再実行できない |
| Git | HEAD `c40e39e`（2026-11-17）、作業ツリーの状態表示309件、うち295件が未追跡エントリ | 直近のCASMI変更はGitHubのこのブランチに反映されていない |
| 大きな成果物 | `data/**`、重み、parquet、提出CSVはGit無視 | GitにはURI・SHA-256・Kaggle版のみ保存する必要がある |

Gitの「未追跡エントリ」はディレクトリを1件と表示する場合があり、実ファイル数ではない。作業ツリーには他の並行作業も含まれるため、一括 `git add -A` しない。

## ResearchForgeとの対応

| 既存CASMI | ResearchForge | 移植条件 |
| --- | --- | --- |
| `experiment_id` | round ID | 元IDを保持して対応表を作る |
| `experiments.md` の仮説・解釈 | proposal・result | 過去の文章は履歴として転記し、未実行の提案と区別する |
| `cv-results.jsonl` の `split_id`、metric、比較種別 | screening/full result | 同一splitのみ比較可能。代理評価をPublic LBと混ぜない |
| `lb-submissions.jsonl` のref、score、kernel version | submission result | 同一refのPENDING/COMPLETEを集約する |
| `configs/`、ソース・データSHA | patch、artifact | 存在するファイルとハッシュを検証し、不明は不明のまま残す |
| 親実験の説明 | DAG edge | 明示された関係だけを結び、スコア順から親を推定しない |

## 推奨する適用順

1. 既存台帳を読み取り専用で正規化し、実験ID、評価条件、提出ID、版、状態、根拠へのリンクを持つJSONを生成する。履歴には `historical` と再現性 `complete/partial/unknown` を付ける。
2. 過去の親子関係はドキュメントとノートブックmanifestで裏付けたものだけ登録する。根拠のない系列を作らない。
3. 今後の各実験に `parent_experiment_id`、Git base/head、差分SHA、config SHA、data/split版、seed、artifact URI/SHA、Kernel ID/version、CV/LBを記録する。コードと設定を選別してGitHubの実験ブランチへ反映する。
4. 生成DAGは既存CASMIダッシュボードに追加できる。研究ループを自動実行する場合だけResearchForgeを別ワークスペースで小規模検証し、現在のADR 0003とTRUST-LB提出経路を正本として保つ。
5. CASMIの長時間NotebookはResearchForgeの既定30分ラウンド制限を超えるため設定変更が必要。コードコンペのhidden rerunと提出枠もゲートで確認する。

この監査はResearchForge導入の決定ではない。全体の実験契約を変更する場合は、Accepted ADR 0003を置換する新ADRを提案する。
