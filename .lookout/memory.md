# Memory

- Privacy: real-inbox SMS never enter this repo. Private pipeline, gold sets and `out/` data live in `../expenses_tracker`; `eval_private_gold.py` writes aggregate counts only. (README, research/SESSION_KNOWLEDGE_LOG.md §2)
- `public_bench.jsonl` shares 97% of template skeletons with train: for scratch models it measures memorization. Select on `val_unseen_tpl`; score `test_unseen_tpl`, `test_holdout_bank` and private gold once per finalist. (log §2.1)
- Byte decoding needs `max_new_tokens` 256: the inherited 96 clips a third of JSON targets and fakes a BPE win. (log §3, B1)
- Colab via colab-mcp: cell calls time out at 3 min, so run sweeps as detached `Popen` workers logging to `/content`; never print >100 KB to cell stdout, it hangs the tab. (log §4, E3/E10)
- Bank names: `--bank-aug-prob 0.35` is what makes unseen banks work (0% to 99.8%); glued `ICICIBANK`-style names need the bank lookahead. (log §7.2)
