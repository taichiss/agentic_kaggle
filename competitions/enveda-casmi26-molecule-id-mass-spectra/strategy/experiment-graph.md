# CASMI experiment history

Generated from the versioned strategy ledgers. See [machine-readable graph](experiment-graph.json).
Only explicit provenance creates a derivation edge. CV baselines create comparison edges.

- Experiments: 159
- CV rows: 271
- Kaggle submissions: 83 (80 scored)
- Derivation edges: 2
- Comparison edges: 6

## Evidence-backed relationships

```mermaid
flowchart LR
  n0["EXP-0025-mist-12k"]
  n1["EXP-20261110-bcf-a"]
  n2["EXP-20261116-mixup-m1"]
  n3["EXP-20261116-mixup-m2"]
  n4["EXP-20261116-mixup-m3"]
  n5["EXP-20261117-mixup-a75m1"]
  n6["EXP-20261117-mixup-m1-ce-strict"]
  n7["EXP-20261117-mixup-m1-weak-085095"]
  n8["EXP-20261206-A-M1-5050"]
  n0 -. compared to .-> n5
  n0 -. compared to .-> n6
  n0 -->|derived from| n8
  n1 -. compared to .-> n2
  n1 -. compared to .-> n3
  n1 -. compared to .-> n4
  n1 -. compared to .-> n7
  n2 -->|derived from| n8
```

Unlinked experiments remain in the JSON index with unknown lineage.
Scores from different CV splits are not combined.

## All experiments

| Experiment ID | CV rows | Kaggle submissions | Best observed Public LB | Provenance |
| --- | ---: | ---: | ---: | --- |
| EXP-0001 | 0 | 0 | — | unknown |
| EXP-0002 | 0 | 0 | — | unknown |
| EXP-0003 | 0 | 0 | — | unknown |
| EXP-0004 | 0 | 0 | — | unknown |
| EXP-0005 | 0 | 0 | — | unknown |
| EXP-0006 | 0 | 0 | — | unknown |
| EXP-0007 | 0 | 0 | — | unknown |
| EXP-0007-all | 3 | 1 | 0.155 | unknown |
| EXP-0007-baseline | 3 | 1 | 0.155 | unknown |
| EXP-0007-ccs | 3 | 1 | 0.155 | unknown |
| EXP-0007-rt | 3 | 1 | 0.155 | unknown |
| EXP-0007-solvent | 3 | 1 | 0.156 | unknown |
| EXP-0008 | 0 | 0 | — | unknown |
| EXP-0009 | 0 | 0 | — | unknown |
| EXP-0010 | 0 | 0 | — | unknown |
| EXP-0010-metadata-isomer | 1 | 1 | 0.473 | unknown |
| EXP-0010-public-0477-control | 1 | 1 | 0.477 | unknown |
| EXP-0011 | 0 | 0 | — | unknown |
| EXP-0011-control | 0 | 1 | 0.155 | unknown |
| EXP-0011-zenodo | 0 | 1 | 0.155 | unknown |
| EXP-0012-hyp2-adduct-balanced | 0 | 1 | 0.477 | unknown |
| EXP-0014-candidate-rescue | 0 | 1 | 0.477 | unknown |
| EXP-0015-reference-fragment-alignment | 0 | 1 | 0.477 | unknown |
| EXP-0016-solvent-only | 1 | 1 | 0.476 | unknown |
| EXP-0017 | 0 | 0 | — | unknown |
| EXP-0017-allsrc-control | 1 | 0 | — | unknown |
| EXP-0017-fragment-formula | 3 | 1 | 0.477 | unknown |
| EXP-0017-np-control | 1 | 0 | — | unknown |
| EXP-0017-np-unprotected | 1 | 0 | — | unknown |
| EXP-0018-main-fpnet | 1 | 1 | 0.429 | unknown |
| EXP-0019-jestr-two-tower | 1 | 1 | 0.476 | unknown |
| EXP-0020 | 0 | 0 | — | unknown |
| EXP-0020-mist-formula | 1 | 1 | 0.478 | unknown |
| EXP-0021-trained-fragment | 1 | 2 | 0.476 | unknown |
| EXP-0022 | 0 | 0 | — | unknown |
| EXP-0022-mist-random8 | 1 | 1 | 0.478 | unknown |
| EXP-0023 | 0 | 0 | — | unknown |
| EXP-0023-mist-random4-hard4 | 1 | 1 | 0.478 | unknown |
| EXP-0024 | 0 | 0 | — | unknown |
| EXP-0024-mist-random4-hard8 | 1 | 1 | 0.478 | unknown |
| EXP-0025 | 0 | 0 | — | unknown |
| EXP-0025-mist-12k | 3 | 1 | 0.479 | unknown |
| EXP-0026-mist-18k | 1 | 1 | 0.479 | unknown |
| EXP-0027 | 0 | 0 | — | unknown |
| EXP-0027-mist-mona-pretrain-12k | 1 | 1 | 0.478 | unknown |
| EXP-0028 | 0 | 0 | — | unknown |
| EXP-0028-alex-0481-reproduction | 0 | 1 | 0.481 | unknown |
| EXP-0029 | 0 | 0 | — | unknown |
| EXP-0029-mist-all-public-pretrain-12k | 1 | 0 | — | unknown |
| EXP-0030 | 0 | 0 | — | unknown |
| EXP-0030-mist-all-public-finetune-50k | 1 | 1 | 0.477 | unknown |
| EXP-0031 | 0 | 0 | — | unknown |
| EXP-0031-0481-mist-leader | 2 | 1 | 0.481 | unknown |
| EXP-0032 | 0 | 0 | — | unknown |
| EXP-0032-mist-full-official-12k | 0 | 1 | 0.479 | unknown |
| EXP-0033 | 0 | 0 | — | unknown |
| EXP-0033-original-mist-leader | 0 | 1 | 0.481 | unknown |
| EXP-20261104-H1-ENSEMBLE | 0 | 1 | 0.472 | unknown |
| EXP-20261109-independent | 0 | 0 | — | unknown |
| EXP-20261109-independent-control | 1 | 0 | — | unknown |
| EXP-20261109-independent-idea1 | 1 | 1 | 0.478 | unknown |
| EXP-20261109-independent-idea3 | 1 | 1 | — | unknown |
| EXP-20261110-bcf | 0 | 0 | — | unknown |
| EXP-20261110-bcf-a | 3 | 0 | — | unknown |
| EXP-20261110-bcf-b | 2 | 1 | 0.478 | unknown |
| EXP-20261110-bcf-c | 2 | 1 | 0.478 | unknown |
| EXP-20261110-bcf-f | 2 | 1 | 0.477 | unknown |
| EXP-20261116-mixup-m1 | 3 | 1 | 0.478 | unknown |
| EXP-20261116-mixup-m2 | 3 | 1 | 0.479 | unknown |
| EXP-20261116-mixup-m3 | 3 | 1 | 0.479 | unknown |
| EXP-20261117-ce-gen-g1-a-overlay | 1 | 1 | 0.457 | unknown |
| EXP-20261117-ce-gen-g1-each | 1 | 1 | 0.456 | unknown |
| EXP-20261117-ce-gen-g2-separate-only | 1 | 1 | 0.467 | unknown |
| EXP-20261117-ce-gen-g3-mild | 1 | 0 | — | unknown |
| EXP-20261117-ce-gen-g4-a-overlay | 1 | 0 | — | unknown |
| EXP-20261117-ce-gen-g4-diverse | 1 | 1 | 0.472 | unknown |
| EXP-20261117-ce-gen-g5-a-overlay | 1 | 1 | 0.470 | unknown |
| EXP-20261117-ce-gen-g5-union | 1 | 0 | — | unknown |
| EXP-20261117-mixup-a75m1 | 3 | 0 | — | unknown |
| EXP-20261117-mixup-m1-ce-strict | 3 | 1 | 0.479 | unknown |
| EXP-20261117-mixup-m1-weak-085095 | 4 | 1 | 0.478 | unknown |
| EXP-20261118-frag-a | 6 | 1 | 0.477 | unknown |
| EXP-20261118-frag-a-control | 6 | 0 | — | unknown |
| EXP-20261118-frag-control492 | 5 | 1 | 0.492 | unknown |
| EXP-20261118-frag-m2 | 6 | 0 | — | unknown |
| EXP-20261118-frag-m3 | 6 | 0 | — | unknown |
| EXP-20261118-frag-post492 | 1 | 1 | 0.492 | unknown |
| EXP-20261118-frag-pre492 | 1 | 1 | 0.492 | unknown |
| EXP-20261118-frag-strict | 6 | 1 | 0.477 | unknown |
| EXP-20261118-frag-weak | 6 | 0 | — | unknown |
| EXP-20261119-0492-18k-post | 1 | 1 | 0.492 | unknown |
| EXP-20261119-0492-a-physical | 1 | 1 | 0.492 | unknown |
| EXP-20261119-0492-a-post | 1 | 1 | 0.492 | unknown |
| EXP-20261119-0492-a-pre | 1 | 1 | 0.492 | unknown |
| EXP-20261119-0492-a-tables | 1 | 1 | 0.492 | unknown |
| EXP-20261120-0492-12k_bc-rrf45 | 2 | 0 | — | unknown |
| EXP-20261120-0492-12k_bc-z35 | 2 | 0 | — | unknown |
| EXP-20261120-0492-12k_bc-z50 | 2 | 0 | — | unknown |
| EXP-20261120-0492-18k-rrf45 | 2 | 0 | — | unknown |
| EXP-20261120-0492-18k-z35 | 2 | 0 | — | unknown |
| EXP-20261120-0492-18k-z50 | 2 | 0 | — | unknown |
| EXP-20261120-0492-18k_bc-rrf45 | 2 | 0 | — | unknown |
| EXP-20261120-0492-18k_bc-z35 | 2 | 0 | — | unknown |
| EXP-20261120-0492-18k_bc-z50 | 2 | 0 | — | unknown |
| EXP-20261120-0492-all | 2 | 1 | 0.492 | unknown |
| EXP-20261120-0492-alt | 2 | 1 | 0.492 | unknown |
| EXP-20261120-0492-fusion | 2 | 1 | 0.492 | unknown |
| EXP-20261120-0492-margin02 | 2 | 0 | — | unknown |
| EXP-20261120-0492-margin05 | 2 | 0 | — | unknown |
| EXP-20261120-0492-mist_guard | 2 | 0 | — | unknown |
| EXP-20261120-0492-mix-rrf45 | 2 | 0 | — | unknown |
| EXP-20261120-0492-mix-z35 | 2 | 0 | — | unknown |
| EXP-20261120-0492-mix-z50 | 2 | 0 | — | unknown |
| EXP-20261120-0492-parent | 2 | 0 | — | unknown |
| EXP-20261120-0492-pc-e004 | 2 | 0 | — | unknown |
| EXP-20261120-0492-pc-raw | 2 | 0 | — | unknown |
| EXP-20261120-0492-pc-rerank | 2 | 0 | — | unknown |
| EXP-20261120-0492-pre-control | 2 | 0 | — | unknown |
| EXP-20261120-0492-pre-full | 2 | 0 | — | unknown |
| EXP-20261120-0492-rescue | 2 | 1 | 0.492 | unknown |
| EXP-20261120-0492-selected-1plus3 | 2 | 0 | — | unknown |
| EXP-20261120-0492-selected-full | 2 | 0 | — | unknown |
| EXP-20261120-0492-swap | 2 | 1 | 0.492 | unknown |
| EXP-20261120-0492-top2 | 2 | 0 | — | unknown |
| EXP-20261120-0492-top5 | 2 | 0 | — | unknown |
| EXP-20261130-frontier-0512 | 0 | 0 | — | unknown |
| EXP-20261130-frontier-0512-aprior_isomer | 0 | 1 | 0.508 | unknown |
| EXP-20261130-frontier-0512-baseline_2add_modcos | 1 | 0 | — | unknown |
| EXP-20261130-frontier-0512-control | 12 | 1 | 0.512 | unknown |
| EXP-20261130-frontier-0512-ext_8add_entropy100 | 1 | 0 | — | unknown |
| EXP-20261130-frontier-0512-ext_8add_hybrid50 | 1 | 0 | — | unknown |
| EXP-20261130-frontier-0512-ext_8add_modcos | 1 | 0 | — | unknown |
| EXP-20261130-frontier-0512-vt_nb | 0 | 1 | 0.512 | unknown |
| EXP-20261201-0512-chemical-top5 | 10 | 1 | 0.502 | unknown |
| EXP-20261201-0512-rule-guarded | 6 | 0 | — | unknown |
| EXP-20261201-0512-rule-literal | 6 | 0 | — | unknown |
| EXP-20261201-0512-rule-repeat | 6 | 0 | — | unknown |
| EXP-20261201-0512-rule-rrf-slot2 | 6 | 0 | — | unknown |
| EXP-20261206-0512-3p2p-GLACIER-UltraMS-cosine-mean | 0 | 1 | — | unknown |
| EXP-20261206-A-M1-5050 | 1 | 1 | 0.478 | partial |
| EXP-casmi26-candidate-neg-downsample-20261206 | 1 | 0 | — | unknown |
| EXP-casmi26-mist-seed-average-20261206 | 1 | 0 | — | unknown |
| EXP-casmi26-pseudo-unknown-one-step | 2 | 0 | — | unknown |
| EXP-casmi26-v80seed-best-1206-run | 2 | 1 | 0.497 | unknown |
| EXP-casmi26-v80seed-resplit-1206-run | 2 | 1 | 0.503 | unknown |
| EXP-casmi26-v80seed-sampling-1206-run | 2 | 1 | — | unknown |
| EXP-casmi26-vtnb-branch-veto | 2 | 1 | 0.508 | unknown |
| EXP-casmi26-vtnb-derivative-tail | 1 | 1 | 0.512 | unknown |
| EXP-casmi26-vtnb-model-exception | 2 | 1 | 0.508 | unknown |
| EXP-casmi26-vtnb-model-gate | 2 | 1 | 0.512 | unknown |
| EXP-casmi26-vtnb-p3-r1-1201 | 0 | 1 | 0.496 | unknown |
| EXP-casmi26-vtnb-p3-r5-1201 | 0 | 1 | 0.495 | unknown |
| EXP-casmi26-vtnb-p5-r1-1201 | 0 | 1 | 0.512 | unknown |
| EXP-casmi26-vtnb-pathway-veto | 6 | 1 | 0.501 | unknown |
| EXP-casmi26-vtnb-pubchem-rank15 | 2 | 1 | 0.511 | unknown |
| EXP-casmi26-vtnb-pubchem-tail-five | 2 | 1 | 0.512 | unknown |
| EXP-casmi26-vtnb-repeat | 2 | 1 | 0.496 | unknown |
| EXP-casmi26-vtnb-repeat-branch | 2 | 1 | 0.512 | unknown |
| EXP-casmi26-vtnb-repeat-floor | 2 | 1 | 0.504 | unknown |
