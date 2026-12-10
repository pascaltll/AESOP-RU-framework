# AESOP-RU: Data & Training Pipeline Documentation

## Overview of the experimental flow

```
Leipzig corpus (815K pairs)
        │
        ▼
[data-processing.py]  ←── uses helper/utils.py for tree parsing
        │                  generates train.source / train.target / val / test
        │                  format: "sentence <sep> full_PS_tree <sep> deleafed_PS_tree"
        │
        ▼
processed_data/ru-paraphrase-NMT-Leipzig-MASK-EXP_10/
        │
        ├── non-exemplar/full/          ← used for Phase 1 training
        │   ├── train.source (81,443 lines)
        │   ├── train.target
        │   ├── val.source (827 lines)
        │   ├── val.target
        │   ├── test.source
        │   └── test.target
        │
        ├── non-exemplar/H2/            ← tree height=2 (trim experiments)
        ├── non-exemplar/H3/            ← tree height=3
        ├── non-exemplar/H4/            ← tree height=4
        ├── non-exemplar/H2_mask/       ← masked variants
        ├── non-exemplar/H3_mask/
        ├── non-exemplar/H4_mask/
        ├── non-exemplar/random_mask_03/ ← random masking at 3%
        ├── non-exemplar/random_mask_05/
        ├── non-exemplar/random_mask_09/
        ├── non-exemplar/random_mask_29/
        └── non-exemplar/random_mask_49/
        │
        ▼
[train_custom_mask.py]  ←── Phase 1: fine-tune ru-BART-large
        │                   launched via run_custom_mask_experiments.sh
        │                   or resume_training.sh / launch_remaining.sh
        │                   uses: accelerate launch, AdamW 8-bit, FP16
        │                   η masking applied at runtime via --mask_probability
        │
        ▼
results/bart-full_custom_mask_XX_seed_YY/
        │   ├── model.safetensors      ← generator checkpoint
        │   ├── config.json
        │   ├── evaluation_results/    ← from Mi_evaluate_final.py
        │   └── DONE                   ← success token
        │
        ▼
[Mi_evaluate_final.py]  ←── evaluates on test set
        │                   BERTScore, ROUGE-L, BLEU
        │
        ▼
results/summary_phase1.csv  ← consolidated metrics
```

## Data format

### Input format (train.source)
Each line has 3 parts separated by `<sep>` (converted to ` ##SEP## ` at load time):

```
Sentence text <sep> Full PS tree with leaves <sep> Deleafed PS tree (target structure)
```

Example:
```
Возникают научные лаборатории <sep> (ПРД (ОСН (СКЗ Возникают) (ПОД (ОПР научные) лаборатории))) <sep> (ПРД (ОСН (СКЗ ) (ПОД (ОПР ) )))
```

### Output format (train.target)
One paraphrase per line:
```
Появляются научные лаборатории
```

## Data subsets explanation

The `_10`, `_30`, `_100` suffixes indicate what percentage of the full
Leipzig corpus was used for preprocessing:

| Subset | % of Leipzig | Pairs used | Used in paper? |
|--------|-------------|------------|----------------|
| MASK-EXP_10 | 10% | ~81,443 train | **Yes** (all results) |
| MASK-EXP_30 | 30% | ~244K train | No (exploratory) |
| Leipzig-100 | 100% | ~815K train | No (too slow for hardware) |

Only `MASK-EXP_10` was used for the published results due to hardware
constraints (2× RTX 2080 Ti, 11 GB each).

## Phase 1 training configuration

| Parameter | Value | Notes |
|-----------|-------|-------|
| Base model | `sn4kebyt3/ru-bart-large` | Russian BART |
| Optimizer | AdamW 8-bit | Memory efficient |
| Learning rate | 5e-5 | |
| Epochs | 4 | |
| Batch size | 2 per GPU | OOM prevention |
| Gradient accumulation | 4 | Effective batch = 8 |
| Precision | FP16 | |
| Max source length | 592 tokens | |
| Max target length | 408 tokens | |
| Warmup steps | 200 | |
| Weight decay | 0.01 | |
| Seeds | 42, 100, 2026 | 3 runs per η |
| η values trained | 0%, 3%, 5%, 9%, 29%, 49%, 65%, 81%, 97% | |
| η values in paper | 0%, 3%, 5%, 9%, 29% | η≥49% = generative collapse |

## Checkpoints generated (results/)

```
bart-full                              ← baseline (η=0%, seed 42 only)
bart-full_baseline_00_seed_{42,100,2026}  ← η=0% with 3 seeds
bart-full_custom_mask_03_seed_{42,100,2026}  ← η=3%
bart-full_custom_mask_05_seed_{42,100,2026}  ← η=5%
bart-full_custom_mask_09_seed_{42,100,2026}  ← η=9%
bart-full_custom_mask_29_seed_{42,100,2026}  ← η=29%
bart-full_custom_mask_49_seed_{42,100,2026}  ← η=49% (collapse)
bart-full_custom_mask_65_seed_42              ← η=65% (collapse)
bart-full_custom_mask_81_seed_42              ← η=81% (collapse)
bart-full_custom_mask_97_seed_42              ← η=97% (collapse)
bart-random_mask_{03,05,09,29,49}             ← random masking variants
```

## Script evolution (by date)

| Date | Script | Purpose |
|------|--------|---------|
| 2025-11-30 | finetune_trainer.py | Original AESOP trainer (from English repo) |
| 2025-11-30 | train_v3.py | First Russian adaptation |
| 2025-12-09 | train_v4.py | Improved version |
| 2026-05-29 | train_custom_mask.py | **Definitive**: Custom Masked Loss |
| 2026-05-29 | run_custom_mask_experiments.sh | Main launcher (η=0-49%) |
| 2026-06-01 | resume_training.sh | Resume remaining seeds |
| 2026-06-05 | launch_remaining.sh | Extra η values (65%, 81%, 97%) |

## Key dependencies chain

```
data-processing.py
  └── helper/utils.py        ← tree trimming, parse manipulation
  └── helper/helper.py        ← additional utilities

train_custom_mask.py
  └── transformers (HuggingFace)
  └── datasets
  └── evaluate (HF metrics)
  └── rouge (py-rouge)
  └── nltk.tree (Tree parsing)
  └── accelerate (distributed training)
  └── bitsandbytes (8-bit optimizer)

Mi_evaluate_final.py
  └── bert_score
  └── sacrebleu
  └── rouge
```

## Files NOT in GitHub (too large, go to HuggingFace)

- `processed_data/` — preprocessed train/val/test splits (~hundreds of MB)
- `results/bart-*/model.safetensors` — model checkpoints (~1.5 GB each)
- `results/bart-*/checkpoint-*/` — intermediate checkpoints
- `auditoria_ligera.zip` — 3.5 GB archive
