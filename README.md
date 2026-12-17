# Auditing the reliability of generated data-agent tasks (DABstep)

Final project, Trustworthy Deep Learning. Question: when we generate tasks whose gold answer is produced by model-written code, how often is the gold wrong or the question ambiguous?

## Layout
- `audit/` – task generator and auditor (`audit.py`), official DABstep scorer (`scorer.py`, from the DABstep release), and all outputs in `out/`
- `analysis/` – dataset statistics, significance tests, reference fee matcher used during review, official 450 questions
- `code/` – reference code for RQ1/RQ2: task generation (`adapt/`), the DABstep agent and scorer, the 9B GRPO training script (`train_dabstep_grpo_9b.sh`) and the evaluation driver. The training framework is **not** included, so this folder does not run on its own.

## Mapping to the course proposal
| Proposal item | Where | Status |
|---|---|---|
| RQ1 effectiveness (Qwen3.5-9B) | `code/`, `analysis/significance.py` | recorded results, single greedy run |
| RQ2 efficiency on DABstep | `audit/rq2_notes.py`, `audit/rq2/` | exploratory: base vs workspace notes (no weight training); `analysis/rq2_efficiency.py` not run |
| RQ3 gold-error audit | `audit/` | 40 of ~100 tasks, with a simplified generator (no typed graphs, perturbed wrong solutions or difficulty filter) |
| Case study of two official questions | – | not done; `analysis/case_study.md` covers two audit failures instead |
| Difficulty-filter ablation (optional) | – | not done |

`code/adapt/` contains some modules that the proposal does not use.

## Reproduce the reported numbers (no API key, no cost)
Python 3.10+, `pip install pandas numpy openai`

```bash
cd audit && python audit.py stats          # defect rates, Wilson intervals, rejection reasons
cd ../analysis && python significance.py   # McNemar and 95% CI
python dataset_stats.py ../audit/data/context   # path optional; without it, payment statistics are skipped
python rq2_efficiency.py base=<eval_output_dir> adapted=<eval_output_dir>   # RQ2; result files are not included
```

## Re-run the audit (costs money)
1. Download the DABstep context files (Hugging Face dataset `adyen/DABstep`, `data/context/`) into `audit/data/context/`.
2. `export OPENROUTER_API_KEY=...`
3. Move `audit/out/` aside, then run `python audit.py generate --n 40`, `answer`, `sheet`; label `out/review.csv`; run `stats`.

The first run cost about $18. Model outputs are not deterministic, so numbers will differ. Model-written code runs behind a simple AST check, which is **not** a real sandbox.

## Method and limitations
- Author model `qwen/qwen3.8-27b`, auditor `anthropic/claude-sonnet-5`, 3 auditor runs per task.
- Reviewed: all 16 tasks where all 3 runs disagreed, plus 20 tasks where at least one agreed (two samples of 10, different seeds).
- Review was AI-assisted (a Claude assistant, the same vendor as the auditor) and confirmed by the author. One reviewer, no delayed re-labelling.
- The official scorer can accept a wrong multi-field answer by comparing only its first number (see `analysis/case_study.md`), so disagreement filtering can miss errors.
- 40 tasks, not the 100 proposed. Rates describe this simplified generator only.
- `significance.py` starts from recorded discordant counts. Per-question model outputs, adapters and answer keys are not included, so training results cannot be reproduced from this repository.

## Authorship and AI assistance
This is a solo project. I designed the study, ran the audit and the notes experiment, and confirmed the review labels. code/ is from my own earlier research (code/third_party/dabstep/ comes from the DABstep release). An AI assistant (Claude) was used to write some of the code, to assist the gold-answer review, and to revise the report.

## RQ2 exploratory run

Qwen3.5-9B through OpenRouter, with and without model-written workspace notes; 17 reviewed generated questions, 3 sampled runs, paired bootstrap over questions.

| metric | base | notes | difference (95% CI) |
|---|---|---|---|
| accuracy (%) | 64.7 | 58.8 | -5.9 [-23.5, 9.8] |
| turns | 6.5 | 6.5 | 0.0 [-0.8, 0.7] |
| prompt tokens | 20,609 | 33,582 | +12,972 [6,150, 20,857] |

The notes (`audit/rq2/notes.md`) contain errors: they say `capture_delay` cannot be determined (it is in `merchant_data.json`, which the note writer was not shown) and omit that empty lists in `fees.json` act as wildcards. They were kept as generated.

Rerun (needs `OPENROUTER_API_KEY`, `audit/data/context`, `audit/out/tasks.jsonl`): `cd audit && python rq2_notes.py`. Saved results are reused; delete `audit/rq2/` to run from scratch.
