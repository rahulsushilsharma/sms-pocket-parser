# SMS Pocket Parser — Architecture Research Leaderboard

All models are scored with exact `tools/ft_eval.py` normalization + merchant snapping.
Always inspect **template-disjoint (`test_unseen_tpl`)** and **bank-disjoint (`test_holdout_bank`)** splits alongside `public_bench.jsonl` (which shares 97% of its synthetic template skeletons with `train.jsonl`).

| Run / Model | Split | Arch / Head | Total Params | Active Params | Est. Int4 MB | FLOPs/SMS (M) | Exact (%) | 95% CI | Kind (%) | Drop FP | CPU p50 (ms) |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **MNN-Pocket-0.3B (LoRA r16, merged, int4 block-64)** *(Baseline)* | `public_bench` | Dense 0.3B / lm | 300.0M | 300.0M | 170.0 | — | **91.7%** | — | 96.0% | 0/100 | 647 *(Pixel 8)* |
| hf_electra_small_full_bankaug_public_bench | `public_bench` | `hf:google/electra-small-discriminator/extractor` | 13.49M | 13.49M | 7.08 | 815.9 | 97.7% | [95.7, 99.3] | 99.3% | 0/100 | — *(GPU 0.0)* |
| hf_electra_small_bankaug_public_bench | `public_bench` | `hf:google/electra-small-discriminator/extractor` | 13.49M | 13.49M | 7.08 | 815.9 | 96.7% | [94.7, 98.7] | 98.3% | 0/100 | — *(GPU 0.0)* |
| v2_ext2m_bpe1024_bankaug_public_bench | `public_bench` | `dense/extractor` | 2.18M | 2.18M | 1.14 | 254.5 | 96.0% | [93.7, 98.0] | 97.7% | 0/100 | — *(GPU 3.7)* |
| FULL_full_ext5m_bpe1024_public_bench | `public_bench` | `dense/extractor` | 5.22M | 5.22M | 2.74 | 625.0 | 96.0% | [93.7, 98.0] | 100.0% | 0/100 | 17.8 |
| FULL_full_ext5m_bitnet_bpe1024_public_bench | `public_bench` | `dense/extractor` | 5.24M | 5.24M | 2.75 | 627.0 | 96.0% | [93.7, 98.0] | 100.0% | 0/100 | 36.3 |
| FULL_full_ext2m_bpe1024_public_bench | `public_bench` | `dense/extractor` | 2.18M | 2.18M | 1.14 | 254.5 | 95.7% | [93.0, 98.0] | 99.7% | 0/100 | 9.7 |
| full_v2_ext2m_bpe1024_bankaug_public_bench | `public_bench` | `dense/extractor` | 2.18M | 2.18M | 1.14 | 250.0 | 95.3% | [92.7, 97.7] | 97.0% | 1/100 | — *(GPU 2.3)* |
| v2_ext5m_bpe1024_bankaug_public_bench | `public_bench` | `dense/extractor` | 5.22M | 5.22M | 2.74 | 625.0 | 95.3% | [93.0, 97.3] | 99.0% | 0/100 | — *(GPU 2.9)* |
| hf_bert_tiny_bankaug_public_bench | `public_bench` | `hf:google/bert_uncased_L-2_H-128_A-2/extractor` | 4.39M | 4.39M | 2.30 | 35.9 | 93.3% | [90.3, 96.0] | 98.0% | 0/100 | — *(GPU 0.0)* |
| full_v2_ext5m_bpe1024_bankaug_public_bench | `public_bench` | `dense/extractor` | 5.22M | 5.22M | 2.74 | 614.1 | 93.3% | [90.3, 96.0] | 100.0% | 0/100 | — *(GPU 2.9)* |
| hf_electra_small_noaug_public_bench | `public_bench` | `hf:google/electra-small-discriminator/extractor` | 13.49M | 13.49M | 7.08 | 815.9 | 88.3% | [84.7, 91.7] | 100.0% | 0/100 | — *(GPU 0.0)* |
| BLIND_ext5m_bpe1024_s1_public_bench | `public_bench` | `dense/extractor` | 5.22M | 5.22M | 2.74 | 625.0 | 87.7% | [83.7, 91.3] | 97.7% | 0/100 | 14.1 |
| BLIND_ext5m_byte_s0_public_bench | `public_bench` | `dense/extractor` | 5.03M | 5.03M | 2.64 | 1167.5 | 87.3% | [83.3, 91.0] | 99.3% | 1/100 | 18.8 |
| hf_bert_tiny_noaug_public_bench | `public_bench` | `hf:google/bert_uncased_L-2_H-128_A-2/extractor` | 4.39M | 4.39M | 2.30 | 35.9 | 86.7% | [82.7, 90.3] | 98.0% | 0/100 | — *(GPU 0.0)* |
| BLIND_ext5m_bpe1024_s2_public_bench | `public_bench` | `dense/extractor` | 5.22M | 5.22M | 2.74 | 625.0 | 86.7% | [82.7, 90.3] | 97.7% | 0/100 | 14.3 |
| BLIND_ext2m_bpe1024_s0_public_bench | `public_bench` | `dense/extractor` | 2.18M | 2.18M | 1.14 | 254.5 | 86.3% | [82.3, 90.3] | 99.3% | 0/100 | 12.3 |
| BLIND_ext5m_bpe1024_s0_public_bench | `public_bench` | `dense/extractor` | 5.22M | 5.22M | 2.74 | 625.0 | 86.3% | [82.3, 90.3] | 100.0% | 0/100 | 14.3 |
| BLIND_ext5m_bpe1024_attnres_public_bench | `public_bench` | `dense/extractor` | 5.23M | 5.23M | 2.74 | 625.6 | 85.7% | [81.7, 89.3] | 98.0% | 0/100 | 20.3 |
| BLIND_ext2m_byte_s0_public_bench | `public_bench` | `dense/extractor` | 2.03M | 2.03M | 1.07 | 482.0 | 84.7% | [80.7, 88.7] | 96.7% | 1/100 | 14.1 |
| BLIND_looped_ext5m_byte_s0_public_bench | `public_bench` | `looped/extractor` | 5.02M | 5.02M | 2.63 | 2741.9 | 84.0% | [79.7, 87.7] | 97.3% | 1/100 | 29.2 |
| BLIND_ext5m_bitnet_s0_public_bench | `public_bench` | `dense/extractor` | 5.05M | 5.05M | 2.65 | 1171.1 | 83.0% | [78.7, 87.3] | 94.3% | 1/100 | 45.1 |
| BLIND_lm5m_compact_s0_public_bench | `public_bench` | `dense/lm` | 5.02M | 5.02M | 2.63 | 1459.8 | 82.0% | [77.3, 86.3] | 98.3% | 0/100 | 240.6 |
| BLIND_looped_lm5m_byte_s0_public_bench | `public_bench` | `looped/lm` | 5.00M | 5.00M | 2.62 | 4546.5 | 81.7% | [77.0, 86.0] | 97.7% | 0/100 | 850.6 |
| BLIND_lm5m_bpe1024_s0_public_bench | `public_bench` | `dense/lm` | 5.21M | 5.21M | 2.74 | 865.2 | 81.0% | [76.3, 85.7] | 97.3% | 0/100 | 187.2 |
| v2_ext5m_bpe1024_bankaug_test_holdout_bank | `test_holdout_bank` | `dense/extractor` | 5.22M | 5.22M | 2.74 | 527.5 | 99.8% | [99.6, 100.0] | 99.9% | 0/0 | — *(GPU 5.2)* |
| hf_electra_small_bankaug_test_holdout_bank | `test_holdout_bank` | `hf:google/electra-small-discriminator/extractor` | 13.49M | 13.49M | 7.08 | 683.1 | 99.4% | [99.0, 99.8] | 99.9% | 0/0 | — *(GPU 0.0)* |
| hf_bert_tiny_bankaug_test_holdout_bank | `test_holdout_bank` | `hf:google/bert_uncased_L-2_H-128_A-2/extractor` | 4.39M | 4.39M | 2.30 | 30.1 | 85.4% | [83.8, 87.0] | 99.9% | 0/0 | — *(GPU 0.0)* |
| v2_ext2m_bpe1024_bankaug_test_holdout_bank | `test_holdout_bank` | `dense/extractor` | 2.18M | 2.18M | 1.14 | 214.2 | 67.6% | [65.6, 69.7] | 99.8% | 0/0 | — *(GPU 4.6)* |
| BLIND_ext2m_byte_s0_test_holdout_bank | `test_holdout_bank` | `dense/extractor` | 2.03M | 2.03M | 1.07 | 408.6 | 0.0% | [0.0, 0.0] | 98.8% | 0/0 | — *(GPU 4.7)* |
| BLIND_ext2m_bpe1024_s0_test_holdout_bank | `test_holdout_bank` | `dense/extractor` | 2.18M | 2.18M | 1.14 | 214.2 | 0.0% | [0.0, 0.0] | 41.6% | 0/0 | — *(GPU 0.5)* |
| hf_bert_tiny_noaug_test_holdout_bank | `test_holdout_bank` | `hf:google/bert_uncased_L-2_H-128_A-2/extractor` | 4.39M | 4.39M | 2.30 | 30.1 | 0.0% | [0.0, 0.0] | 99.9% | 0/0 | — *(GPU 0.0)* |
| BLIND_looped_lm5m_byte_s0_test_holdout_bank | `test_holdout_bank` | `looped/lm` | 5.00M | 5.00M | 2.62 | 5002.2 | 0.0% | [0.0, 0.0] | 98.5% | 0/0 | — *(GPU 30.3)* |
| BLIND_looped_ext5m_byte_s0_test_holdout_bank | `test_holdout_bank` | `looped/extractor` | 5.02M | 5.02M | 2.63 | 2343.2 | 0.0% | [0.0, 0.0] | 98.9% | 0/0 | — *(GPU 4.9)* |
| BLIND_lm5m_compact_s0_test_holdout_bank | `test_holdout_bank` | `dense/lm` | 5.02M | 5.02M | 2.63 | 1403.5 | 0.0% | [0.0, 0.0] | 97.2% | 0/0 | — *(GPU 10.2)* |
| BLIND_ext5m_byte_s0_test_holdout_bank | `test_holdout_bank` | `dense/extractor` | 5.03M | 5.03M | 2.64 | 993.9 | 0.0% | [0.0, 0.0] | 99.9% | 0/0 | — *(GPU 4.7)* |
| BLIND_ext5m_bitnet_s0_test_holdout_bank | `test_holdout_bank` | `dense/extractor` | 5.05M | 5.05M | 2.65 | 997.1 | 0.0% | [0.0, 0.0] | 98.2% | 0/0 | — *(GPU 5.1)* |
| BLIND_lm5m_bpe1024_s0_test_holdout_bank | `test_holdout_bank` | `dense/lm` | 5.21M | 5.21M | 2.74 | 861.2 | 0.0% | [0.0, 0.0] | 99.3% | 0/0 | — *(GPU 8.4)* |
| BLIND_ext5m_bpe1024_s0_test_holdout_bank | `test_holdout_bank` | `dense/extractor` | 5.22M | 5.22M | 2.74 | 527.5 | 0.0% | [0.0, 0.0] | 100.0% | 0/0 | — *(GPU 3.1)* |
| BLIND_ext5m_bpe1024_s1_test_holdout_bank | `test_holdout_bank` | `dense/extractor` | 5.22M | 5.22M | 2.74 | 527.5 | 0.0% | [0.0, 0.0] | 97.1% | 0/0 | — *(GPU 3.0)* |
| BLIND_ext5m_bpe1024_s2_test_holdout_bank | `test_holdout_bank` | `dense/extractor` | 5.22M | 5.22M | 2.74 | 527.5 | 0.0% | [0.0, 0.0] | 79.2% | 0/0 | — *(GPU 2.3)* |
| BLIND_ext5m_bpe1024_attnres_test_holdout_bank | `test_holdout_bank` | `dense/extractor` | 5.23M | 5.23M | 2.74 | 528.0 | 0.0% | [0.0, 0.0] | 98.2% | 0/0 | — *(GPU 3.3)* |
| hf_electra_small_noaug_test_holdout_bank | `test_holdout_bank` | `hf:google/electra-small-discriminator/extractor` | 13.49M | 13.49M | 7.08 | 683.1 | 0.0% | [0.0, 0.0] | 100.0% | 0/0 | — *(GPU 0.0)* |
| FULL_full_ext2m_bpe1024_test_unseen_tpl | `test_unseen_tpl` | `dense/extractor` | 2.18M | 2.18M | 1.14 | 290.9 | 98.0% | [97.3, 98.7] | 99.8% | 0/612 | — *(GPU 2.8)* |
| v2_ext2m_bpe1024_bankaug_test_unseen_tpl | `test_unseen_tpl` | `dense/extractor` | 2.18M | 2.18M | 1.14 | 290.9 | 98.0% | [97.3, 98.6] | 98.8% | 0/612 | — *(GPU 3.3)* |
| hf_electra_small_full_bankaug_test_unseen_tpl | `test_unseen_tpl` | `hf:google/electra-small-discriminator/extractor` | 13.49M | 13.49M | 7.08 | 872.8 | 97.8% | [97.1, 98.5] | 99.4% | 0/612 | — *(GPU 0.0)* |
| BLIND_ext5m_bpe1024_s0_test_unseen_tpl | `test_unseen_tpl` | `dense/extractor` | 5.22M | 5.22M | 2.74 | 712.8 | 97.1% | [96.3, 97.9] | 99.9% | 0/612 | — *(GPU 2.9)* |
| hf_electra_small_noaug_test_unseen_tpl | `test_unseen_tpl` | `hf:google/electra-small-discriminator/extractor` | 13.49M | 13.49M | 7.08 | 872.8 | 97.0% | [96.2, 97.8] | 98.5% | 0/612 | — *(GPU 0.0)* |
| full_v2_ext2m_bpe1024_bankaug_test_unseen_tpl | `test_unseen_tpl` | `dense/extractor` | 2.18M | 2.18M | 1.14 | 290.9 | 96.9% | [96.1, 97.8] | 98.8% | 0/612 | — *(GPU 3.2)* |
| BLIND_ext5m_bpe1024_s2_test_unseen_tpl | `test_unseen_tpl` | `dense/extractor` | 5.22M | 5.22M | 2.74 | 712.8 | 96.9% | [96.0, 97.6] | 99.6% | 0/612 | — *(GPU 2.9)* |
| BLIND_ext5m_byte_s0_test_unseen_tpl | `test_unseen_tpl` | `dense/extractor` | 5.03M | 5.03M | 2.64 | 1380.6 | 96.3% | [95.4, 97.2] | 98.1% | 0/612 | — *(GPU 4.2)* |
| hf_bert_tiny_noaug_test_unseen_tpl | `test_unseen_tpl` | `hf:google/bert_uncased_L-2_H-128_A-2/extractor` | 4.39M | 4.39M | 2.30 | 38.5 | 96.2% | [95.3, 97.0] | 97.5% | 0/612 | — *(GPU 0.0)* |
| hf_bert_tiny_bankaug_test_unseen_tpl | `test_unseen_tpl` | `hf:google/bert_uncased_L-2_H-128_A-2/extractor` | 4.39M | 4.39M | 2.30 | 38.5 | 96.2% | [95.3, 97.0] | 97.5% | 0/612 | — *(GPU 0.0)* |
| FULL_full_ext5m_bpe1024_test_unseen_tpl | `test_unseen_tpl` | `dense/extractor` | 5.22M | 5.22M | 2.74 | 712.8 | 96.2% | [95.3, 97.1] | 100.0% | 0/612 | — *(GPU 2.9)* |
| hf_electra_small_bankaug_test_unseen_tpl | `test_unseen_tpl` | `hf:google/electra-small-discriminator/extractor` | 13.49M | 13.49M | 7.08 | 872.8 | 96.1% | [95.1, 97.0] | 97.5% | 0/612 | — *(GPU 0.0)* |
| v2_ext5m_bpe1024_bankaug_test_unseen_tpl | `test_unseen_tpl` | `dense/extractor` | 5.22M | 5.22M | 2.74 | 712.8 | 96.0% | [95.0, 96.9] | 98.0% | 0/612 | — *(GPU 4.0)* |
| FULL_full_ext5m_bitnet_bpe1024_test_unseen_tpl | `test_unseen_tpl` | `dense/extractor` | 5.24M | 5.24M | 2.75 | 715.1 | 95.9% | [95.0, 96.9] | 98.6% | 0/612 | — *(GPU 3.2)* |
| ci_ext2m_bpe1024_s2_test_unseen_tpl | `test_unseen_tpl` | `dense/extractor` | 2.18M | 2.18M | 1.14 | 290.9 | 95.9% | [94.9, 96.7] | 99.2% | 0/612 | — *(GPU 4.2)* |
| BLIND_ext5m_bpe1024_attnres_test_unseen_tpl | `test_unseen_tpl` | `dense/extractor` | 5.23M | 5.23M | 2.74 | 713.4 | 95.7% | [94.8, 96.6] | 97.7% | 0/612 | — *(GPU 3.0)* |
| full_v2_ext5m_bpe1024_bankaug_test_unseen_tpl | `test_unseen_tpl` | `dense/extractor` | 5.22M | 5.22M | 2.74 | 712.8 | 95.6% | [94.6, 96.6] | 99.8% | 1/612 | — *(GPU 3.7)* |
| BLIND_ext2m_bpe1024_s0_test_unseen_tpl | `test_unseen_tpl` | `dense/extractor` | 2.18M | 2.18M | 1.14 | 290.9 | 95.4% | [94.4, 96.3] | 98.5% | 0/612 | — *(GPU 2.8)* |
| BLIND_ext5m_bpe1024_s1_test_unseen_tpl | `test_unseen_tpl` | `dense/extractor` | 5.22M | 5.22M | 2.74 | 712.8 | 95.3% | [94.2, 96.2] | 97.3% | 0/612 | — *(GPU 2.9)* |
| BLIND_ext2m_byte_s0_test_unseen_tpl | `test_unseen_tpl` | `dense/extractor` | 2.03M | 2.03M | 1.07 | 572.7 | 94.5% | [93.3, 95.5] | 98.5% | 0/612 | — *(GPU 4.3)* |
| ci_ext2m_bpe1024_s1_test_unseen_tpl | `test_unseen_tpl` | `dense/extractor` | 2.18M | 2.18M | 1.14 | 290.9 | 94.3% | [93.2, 95.4] | 97.5% | 0/612 | — *(GPU 3.7)* |
| ci_ext5m_byte_s1_test_unseen_tpl | `test_unseen_tpl` | `dense/extractor` | 5.03M | 5.03M | 2.64 | 1380.6 | 94.3% | [93.2, 95.3] | 96.0% | 0/612 | — *(GPU 6.4)* |
| BLIND_looped_ext5m_byte_s0_test_unseen_tpl | `test_unseen_tpl` | `looped/extractor` | 5.02M | 5.02M | 2.63 | 3227.9 | 94.1% | [93.0, 95.1] | 98.3% | 2/612 | — *(GPU 4.5)* |
| ci_ext5m_byte_s2_test_unseen_tpl | `test_unseen_tpl` | `dense/extractor` | 5.03M | 5.03M | 2.64 | 1380.6 | 93.8% | [92.7, 94.9] | 96.1% | 0/612 | — *(GPU 5.9)* |
| ci_lm5m_bpe1024_s2_test_unseen_tpl | `test_unseen_tpl` | `dense/lm` | 5.21M | 5.21M | 2.74 | 954.4 | 93.1% | [91.8, 94.1] | 98.7% | 0/612 | — *(GPU 10.8)* |
| BLIND_lm5m_compact_s0_test_unseen_tpl | `test_unseen_tpl` | `dense/lm` | 5.02M | 5.02M | 2.63 | 1665.4 | 93.0% | [91.6, 94.2] | 97.8% | 3/612 | — *(GPU 10.6)* |
| BLIND_looped_lm5m_byte_s0_test_unseen_tpl | `test_unseen_tpl` | `looped/lm` | 5.00M | 5.00M | 2.62 | 5021.7 | 92.9% | [91.6, 94.1] | 97.6% | 0/612 | — *(GPU 32.8)* |
| ci_lm5m_bpe1024_s1_test_unseen_tpl | `test_unseen_tpl` | `dense/lm` | 5.21M | 5.21M | 2.74 | 954.4 | 92.7% | [91.3, 93.8] | 99.0% | 0/612 | — *(GPU 11.9)* |
| BLIND_lm5m_bpe1024_s0_test_unseen_tpl | `test_unseen_tpl` | `dense/lm` | 5.21M | 5.21M | 2.74 | 954.4 | 92.7% | [91.4, 93.8] | 97.3% | 0/612 | — *(GPU 9.6)* |
| BLIND_ext5m_bitnet_s0_test_unseen_tpl | `test_unseen_tpl` | `dense/extractor` | 5.05M | 5.05M | 2.65 | 1384.9 | 92.3% | [91.0, 93.5] | 95.3% | 0/612 | — *(GPU 5.0)* |
| fin_ext2m_bpe1024_s0_val_id | `val_id` | `dense/extractor` | 2.18M | 2.18M | 1.14 | 290.9 | 99.7% | [99.3, 100.0] | 100.0% | 0/266 | 11.0 |
| extractor_5m_byte_val_id | `val_id` | `dense/extractor` | 5.03M | 5.03M | 2.64 | 1368.6 | 99.7% | [99.3, 100.0] | 100.0% | 0/266 | 18.8 |
| s2_ext5m_diff_attn_val_id | `val_id` | `dense/extractor` | 5.03M | 5.03M | 2.64 | 1368.8 | 99.7% | [99.3, 100.0] | 100.0% | 0/266 | 25.1 |
| s2_ext5m_mhc_val_id | `val_id` | `dense/extractor` | 5.05M | 5.05M | 2.65 | 1373.3 | 99.7% | [99.3, 100.0] | 100.0% | 0/266 | 28.9 |
| s2_ext5m_bpe1024_val_id | `val_id` | `dense/extractor` | 5.22M | 5.22M | 2.74 | 712.8 | 99.7% | [99.3, 100.0] | 100.0% | 0/266 | 16.9 |
| fin_ext5m_bpe1024_s2_val_id | `val_id` | `dense/extractor` | 5.22M | 5.22M | 2.74 | 712.8 | 99.7% | [99.3, 100.0] | 100.0% | 0/266 | 18.1 |
| s4_extractor_15m_val_id | `val_id` | `dense/extractor` | 15.05M | 15.05M | 7.90 | 3978.4 | 99.7% | [99.3, 100.0] | 100.0% | 0/266 | 28.0 |
| s1_looped_extractor_2m_val_id | `val_id` | `looped/extractor` | 2.01M | 2.01M | 1.05 | 1315.8 | 99.6% | [99.0, 100.0] | 99.9% | 0/266 | 23.1 |
| extractor_2m_byte_val_id | `val_id` | `dense/extractor` | 2.03M | 2.03M | 1.07 | 567.6 | 99.6% | [99.0, 100.0] | 99.9% | 0/266 | 13.6 |
| s2_ext5m_adamw_val_id | `val_id` | `dense/extractor` | 5.03M | 5.03M | 2.64 | 1368.6 | 99.6% | [99.2, 100.0] | 100.0% | 0/266 | 19.0 |
| s2_ext5m_bitnet_val_id | `val_id` | `dense/extractor` | 5.05M | 5.05M | 2.65 | 1372.9 | 99.6% | [99.0, 100.0] | 99.9% | 0/266 | 45.3 |
| s2_ext5m_gated_v_val_id | `val_id` | `dense/extractor` | 5.16M | 5.16M | 2.71 | 1401.4 | 99.6% | [99.0, 100.0] | 99.9% | 0/266 | 19.5 |
| s2_ext5m_attnres_val_id | `val_id` | `dense/extractor` | 5.03M | 5.03M | 2.64 | 1369.8 | 99.4% | [98.9, 99.9] | 100.0% | 0/266 | 22.1 |
| fin_ext5m_bpe1024_s1_val_id | `val_id` | `dense/extractor` | 5.22M | 5.22M | 2.74 | 712.8 | 99.4% | [98.9, 99.9] | 99.7% | 0/266 | 15.2 |
| fin_ext5m_bpe1024_attnres_val_id | `val_id` | `dense/extractor` | 5.23M | 5.23M | 2.74 | 713.4 | 99.3% | [98.6, 99.9] | 100.0% | 0/266 | 18.5 |
| s2_lm5m_compact_target_val_id | `val_id` | `dense/lm` | 5.02M | 5.02M | 2.63 | 1664.4 | 98.7% | [97.8, 99.4] | 100.0% | 0/266 | 257.1 |
| looped_extractor_5m_byte_val_id | `val_id` | `looped/extractor` | 5.02M | 5.02M | 2.63 | 3200.7 | 98.6% | [97.6, 99.4] | 99.9% | 0/266 | 27.6 |
| s2_lm5m_bpe1024_val_id | `val_id` | `dense/lm` | 5.21M | 5.21M | 2.74 | 943.7 | 98.5% | [97.3, 99.3] | 100.0% | 0/266 | 204.2 |
| relaxed_recursive_5m_byte_val_id | `val_id` | `looped/lm` | 5.02M | 4.96M | 2.64 | 4991.9 | 98.2% | [97.0, 99.2] | 100.0% | 0/266 | 891.8 |
| looped_5m_byte_val_id | `val_id` | `looped/lm` | 5.00M | 5.00M | 2.62 | 4993.6 | 97.9% | [96.8, 99.0] | 99.9% | 0/266 | 962.0 |
| s2_lm5m_causal_only_val_id | `val_id` | `dense/lm` | 5.02M | 5.02M | 2.63 | 2088.2 | 97.9% | [96.8, 98.9] | 100.0% | 0/266 | 711.7 |
| dense_5m_byte_val_id | `val_id` | `dense/lm` | 5.02M | 5.02M | 2.63 | 2151.6 | 97.6% | [96.3, 98.6] | 100.0% | 0/266 | 620.2 |
| dense_2m_byte_val_id | `val_id` | `dense/lm` | 2.03M | 2.03M | 1.06 | 894.1 | 74.5% | [71.2, 77.6] | 100.0% | 0/266 | 423.8 |
| moe_5m_byte_val_id | `val_id` | `moe/lm` | 5.01M | 2.10M | 2.63 | 919.6 | 70.6% | [67.2, 73.8] | 100.0% | 0/266 | 789.3 |
| looped_moe_5m_byte_val_id | `val_id` | `looped_moe/lm` | 5.05M | 2.91M | 2.65 | 3025.7 | 69.9% | [66.4, 73.4] | 100.0% | 0/266 | 1360.2 |
| hf_electra_small_full_bankaug_val_unseen_tpl | `val_unseen_tpl` | `hf:google/electra-small-discriminator/extractor` | 13.49M | 13.49M | 7.08 | 834.8 | 96.5% | [95.6, 97.4] | 98.5% | 0/557 | 22.8 |
| hf_electra_small_bankaug_val_unseen_tpl | `val_unseen_tpl` | `hf:google/electra-small-discriminator/extractor` | 13.49M | 13.49M | 7.08 | 834.8 | 96.3% | [95.4, 97.2] | 98.5% | 0/557 | 30.5 |
| v2_ext2m_bpe1024_bankaug_val_unseen_tpl | `val_unseen_tpl` | `dense/extractor` | 2.18M | 2.18M | 1.14 | 277.2 | 96.2% | [95.2, 97.1] | 98.5% | 0/557 | 12.7 |
| full_v2_ext2m_bpe1024_bankaug_val_unseen_tpl | `val_unseen_tpl` | `dense/extractor` | 2.18M | 2.18M | 1.14 | 277.2 | 95.7% | [94.7, 96.6] | 97.7% | 11/557 | 12.2 |
| ci_ext2m_bpe1024_s2_val_unseen_tpl | `val_unseen_tpl` | `dense/extractor` | 2.18M | 2.18M | 1.14 | 277.2 | 95.6% | [94.6, 96.6] | 98.4% | 0/557 | — *(GPU 3.1)* |
| v2_ext5m_bpe1024_bankaug_val_unseen_tpl | `val_unseen_tpl` | `dense/extractor` | 5.22M | 5.22M | 2.74 | 679.7 | 95.5% | [94.5, 96.4] | 98.5% | 0/557 | 18.9 |
| full_v2_ext5m_bpe1024_bankaug_val_unseen_tpl | `val_unseen_tpl` | `dense/extractor` | 5.22M | 5.22M | 2.74 | 679.7 | 95.2% | [94.2, 96.2] | 99.3% | 3/557 | 21.8 |
| fin_ext5m_bpe1024_s2_val_unseen | `val_unseen_tpl` | `dense/extractor` | 5.22M | 5.22M | 2.74 | 679.7 | 94.8% | [93.8, 95.9] | 98.5% | 0/557 | 14.4 |
| hf_bert_tiny_bankaug_val_unseen_tpl | `val_unseen_tpl` | `hf:google/bert_uncased_L-2_H-128_A-2/extractor` | 4.39M | 4.39M | 2.30 | 36.8 | 94.7% | [93.7, 95.7] | 98.5% | 0/557 | 5.9 |
| hf_electra_small_noaug_val_unseen_tpl | `val_unseen_tpl` | `hf:google/electra-small-discriminator/extractor` | 13.49M | 13.49M | 7.08 | 834.8 | 94.3% | [93.2, 95.4] | 98.5% | 0/557 | 32.1 |
| hf_bert_tiny_noaug_val_unseen_tpl | `val_unseen_tpl` | `hf:google/bert_uncased_L-2_H-128_A-2/extractor` | 4.39M | 4.39M | 2.30 | 36.8 | 94.1% | [93.0, 95.2] | 98.5% | 0/557 | 6.5 |
| fin_ext5m_bpe1024_s1_val_unseen | `val_unseen_tpl` | `dense/extractor` | 5.22M | 5.22M | 2.74 | 679.7 | 93.9% | [92.7, 95.0] | 97.9% | 0/557 | 14.3 |
| extractor_5m_byte_val_unseen | `val_unseen_tpl` | `dense/extractor` | 5.03M | 5.03M | 2.64 | 1273.4 | 93.8% | [92.7, 94.9] | 97.6% | 11/557 | 18.5 |
| fin_ext5m_bpe1024_attnres_val_unseen | `val_unseen_tpl` | `dense/extractor` | 5.23M | 5.23M | 2.74 | 680.3 | 93.8% | [92.7, 94.9] | 97.7% | 13/557 | 17.9 |
| fin_ext2m_bpe1024_s0_val_unseen | `val_unseen_tpl` | `dense/extractor` | 2.18M | 2.18M | 1.14 | 277.2 | 93.7% | [92.5, 94.8] | 97.9% | 0/557 | 12.3 |
| ci_ext2m_bpe1024_s1_val_unseen_tpl | `val_unseen_tpl` | `dense/extractor` | 2.18M | 2.18M | 1.14 | 277.2 | 93.7% | [92.5, 94.8] | 98.0% | 7/557 | — *(GPU 2.8)* |
| s2_ext5m_bpe1024_val_unseen | `val_unseen_tpl` | `dense/extractor` | 5.22M | 5.22M | 2.74 | 679.7 | 93.6% | [92.5, 94.8] | 98.4% | 0/557 | 13.7 |
| s2_ext5m_attnres_val_unseen | `val_unseen_tpl` | `dense/extractor` | 5.03M | 5.03M | 2.64 | 1274.5 | 93.2% | [92.1, 94.3] | 97.6% | 10/557 | 22.3 |
| ci_ext5m_byte_s2_val_unseen_tpl | `val_unseen_tpl` | `dense/extractor` | 5.03M | 5.03M | 2.64 | 1273.4 | 93.1% | [91.9, 94.3] | 97.7% | 6/557 | — *(GPU 5.8)* |
| ci_ext5m_byte_s1_val_unseen_tpl | `val_unseen_tpl` | `dense/extractor` | 5.03M | 5.03M | 2.64 | 1273.4 | 93.0% | [91.8, 94.3] | 95.9% | 14/557 | — *(GPU 6.1)* |
| extractor_2m_byte_val_unseen | `val_unseen_tpl` | `dense/extractor` | 2.03M | 2.03M | 1.07 | 527.0 | 92.8% | [91.6, 94.1] | 96.6% | 16/557 | 13.0 |
| s4_extractor_15m_val_unseen | `val_unseen_tpl` | `dense/extractor` | 15.05M | 15.05M | 7.90 | 3709.4 | 92.2% | [91.0, 93.5] | 97.9% | 10/557 | 27.5 |
| looped_extractor_5m_byte_val_unseen | `val_unseen_tpl` | `looped/extractor` | 5.02M | 5.02M | 2.63 | 2983.9 | 92.2% | [91.0, 93.5] | 97.7% | 9/557 | 29.0 |
| s3_looped_ext5m_T4 | `val_unseen_tpl` | `looped/extractor` | 5.02M | 5.02M | 2.63 | 2983.9 | 92.2% | [91.0, 93.5] | 97.7% | 9/557 | 32.8 |
| s3_looped_ext5m_T6 | `val_unseen_tpl` | `looped/extractor` | 5.02M | 5.02M | 2.63 | 4156.9 | 92.1% | [90.8, 93.4] | 97.6% | 7/557 | 48.0 |
| ci_ext5m_byte_adamw_s2_val_unseen_tpl | `val_unseen_tpl` | `dense/extractor` | 5.03M | 5.03M | 2.64 | 1273.4 | 92.1% | [90.9, 93.4] | 95.5% | 18/557 | — *(GPU 5.4)* |
| s3_looped_ext5m_T3 | `val_unseen_tpl` | `looped/extractor` | 5.02M | 5.02M | 2.63 | 2397.4 | 92.1% | [90.9, 93.3] | 97.8% | 9/557 | 29.5 |
| s3_looped_ext5m_T8 | `val_unseen_tpl` | `looped/extractor` | 5.02M | 5.02M | 2.63 | 5329.9 | 92.0% | [90.8, 93.3] | 97.3% | 7/557 | 57.6 |
| s2_ext5m_diff_attn_val_unseen | `val_unseen_tpl` | `dense/extractor` | 5.03M | 5.03M | 2.64 | 1273.5 | 92.0% | [90.8, 93.3] | 96.2% | 22/557 | 31.6 |
| s2_ext5m_gated_v_val_unseen | `val_unseen_tpl` | `dense/extractor` | 5.16M | 5.16M | 2.71 | 1304.1 | 91.9% | [90.7, 93.3] | 97.2% | 16/557 | 18.9 |
| ci_ext5m_byte_adamw_s1_val_unseen_tpl | `val_unseen_tpl` | `dense/extractor` | 5.03M | 5.03M | 2.64 | 1273.4 | 91.8% | [90.5, 93.1] | 96.2% | 17/557 | — *(GPU 6.5)* |
| s2_ext5m_mhc_val_unseen | `val_unseen_tpl` | `dense/extractor` | 5.05M | 5.05M | 2.65 | 1277.7 | 91.7% | [90.4, 93.0] | 97.7% | 4/557 | 28.7 |
| s3_looped_ext5m_T12 | `val_unseen_tpl` | `looped/extractor` | 5.02M | 5.02M | 2.63 | 7675.8 | 91.6% | [90.4, 92.9] | 97.2% | 7/557 | 67.9 |
| s2_ext5m_adamw_val_unseen | `val_unseen_tpl` | `dense/extractor` | 5.03M | 5.03M | 2.64 | 1273.4 | 91.6% | [90.3, 92.9] | 96.0% | 14/557 | 17.9 |
| s3_looped_ext5m_T2 | `val_unseen_tpl` | `looped/extractor` | 5.02M | 5.02M | 2.63 | 1810.9 | 91.5% | [90.3, 92.9] | 97.8% | 10/557 | 18.5 |
| s2_lm5m_bpe1024_val_unseen | `val_unseen_tpl` | `dense/lm` | 5.21M | 5.21M | 2.74 | 920.8 | 91.5% | [90.2, 92.8] | 97.5% | 5/557 | 201.1 |
| ci_lm5m_bpe1024_s2_val_unseen_tpl | `val_unseen_tpl` | `dense/lm` | 5.21M | 5.21M | 2.74 | 920.8 | 91.1% | [89.8, 92.4] | 98.2% | 0/557 | — *(GPU 10.9)* |
| s1_looped_extractor_2m_val_unseen | `val_unseen_tpl` | `looped/extractor` | 2.01M | 2.01M | 1.05 | 1223.2 | 90.8% | [89.5, 92.2] | 95.2% | 24/557 | 21.6 |
| s2_ext5m_bitnet_val_unseen | `val_unseen_tpl` | `dense/extractor` | 5.05M | 5.05M | 2.65 | 1277.4 | 90.0% | [88.7, 91.5] | 93.3% | 18/557 | 45.0 |
| s3_looped_lm5m_T2_cd0.0 | `val_unseen_tpl` | `looped/lm` | 5.00M | 5.00M | 2.62 | 2908.8 | 89.3% | [87.8, 90.7] | 97.0% | 3/557 | — *(GPU 19.5)* |
| s2_lm5m_compact_target_val_unseen | `val_unseen_tpl` | `dense/lm` | 5.02M | 5.02M | 2.63 | 1556.4 | 89.1% | [87.5, 90.5] | 95.7% | 13/557 | 270.9 |
| dense_5m_byte_val_unseen | `val_unseen_tpl` | `dense/lm` | 5.02M | 5.02M | 2.63 | 2040.5 | 89.0% | [87.5, 90.4] | 94.6% | 8/557 | 646.6 |
| ci_lm5m_bpe1024_s1_val_unseen_tpl | `val_unseen_tpl` | `dense/lm` | 5.21M | 5.21M | 2.74 | 920.8 | 88.8% | [87.1, 90.3] | 96.8% | 21/557 | — *(GPU 12.7)* |
| looped_5m_byte_val_unseen | `val_unseen_tpl` | `looped/lm` | 5.00M | 5.00M | 2.62 | 4796.3 | 88.7% | [87.1, 90.2] | 97.0% | 3/557 | 903.4 |
| s3_looped_lm5m_T4_cd0.0 | `val_unseen_tpl` | `looped/lm` | 5.00M | 5.00M | 2.62 | 4796.3 | 88.7% | [87.1, 90.2] | 97.0% | 3/557 | — *(GPU 32.0)* |
| s3_looped_lm5m_T4_cd0.25 | `val_unseen_tpl` | `looped/lm` | 5.00M | 5.00M | 2.62 | 4796.3 | 88.6% | [87.1, 90.2] | 97.0% | 3/557 | — *(GPU 35.5)* |
| s3_looped_lm5m_T6_cd0.0 | `val_unseen_tpl` | `looped/lm` | 5.00M | 5.00M | 2.62 | 6683.8 | 88.6% | [87.0, 90.1] | 97.1% | 2/557 | — *(GPU 43.9)* |
| s2_lm5m_causal_only_val_unseen | `val_unseen_tpl` | `dense/lm` | 5.02M | 5.02M | 2.63 | 1984.9 | 88.6% | [87.1, 90.0] | 96.2% | 4/557 | 596.2 |
| s3_looped_lm5m_T4_cd0.5 | `val_unseen_tpl` | `looped/lm` | 5.00M | 5.00M | 2.62 | 4796.3 | 88.5% | [86.9, 90.1] | 97.1% | 3/557 | — *(GPU 35.9)* |
| s3_looped_lm5m_T6_cd0.25 | `val_unseen_tpl` | `looped/lm` | 5.00M | 5.00M | 2.62 | 6683.8 | 88.5% | [87.1, 90.0] | 97.1% | 2/557 | — *(GPU 46.0)* |
| s3_looped_lm5m_T8_cd0.0 | `val_unseen_tpl` | `looped/lm` | 5.00M | 5.00M | 2.62 | 8571.3 | 88.5% | [86.9, 90.0] | 97.1% | 2/557 | — *(GPU 56.9)* |
| s3_looped_lm5m_T12_cd0.0 | `val_unseen_tpl` | `looped/lm` | 5.00M | 5.00M | 2.62 | 12346.4 | 88.2% | [86.7, 89.8] | 97.1% | 2/557 | — *(GPU 80.7)* |
| relaxed_recursive_5m_byte_val_unseen | `val_unseen_tpl` | `looped/lm` | 5.02M | 4.96M | 2.64 | 4769.3 | 87.1% | [85.4, 88.6] | 92.4% | 23/557 | 923.2 |
| dense_2m_byte_val_unseen | `val_unseen_tpl` | `dense/lm` | 2.03M | 2.03M | 1.06 | 855.8 | 61.6% | [59.5, 64.0] | 94.5% | 27/557 | 434.3 |
| moe_5m_byte_val_unseen | `val_unseen_tpl` | `moe/lm` | 5.01M | 2.10M | 2.63 | 880.3 | 60.6% | [58.3, 62.9] | 94.8% | 20/557 | 807.4 |
| looped_moe_5m_byte_val_unseen | `val_unseen_tpl` | `looped_moe/lm` | 5.05M | 2.91M | 2.65 | 2871.3 | 60.4% | [57.9, 62.7] | 96.5% | 2/557 | 1374.0 |
