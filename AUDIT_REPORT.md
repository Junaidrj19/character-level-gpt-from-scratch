# Audit Report

## Scope

Audited every Python script, configuration, data file layout, tokenizer, and checkpoint metadata in the project. The aim was to verify correctness, improve reproducibility, add documentation and plotting support, and preserve the original experiments and checkpoints.

Files inspected: `model.py`, `tokenizer.py`, `build_tokenizer.py`, `dataset.py`, `pretrain.py`, `finetune.py`, `scratch_baseline.py`, `evaluate_comparison.py`, `benchmark_device.py`, `benchmark_training.py`, `benchmark_scaling.py`, `download_dataset.py`, `inspect_dataset.py`, plus `config/tokenizer.json`, `data/`, and all four checkpoint files.

## Audit checklist and findings

| Area | Checked | Finding |
|---|---|---|
| Model dimensions | Embedding 64, heads 4, head size 16, layers 4, context 64, vocab 5,006 | Correct. Instantiated model has 849,166 parameters, matching the project notes. |
| Causal masking | Lower-triangular mask registered as buffer and sliced to `T` | Correct. Future positions are masked before softmax. |
| Attention scaling | Attention scores multiplied by `C**-0.5` | **Nonstandard:** `C` is `n_embd` (64), not `head_size` (16). Left unchanged to preserve existing checkpoints; flagged below. |
| Positional embeddings | Learned embedding of shape `(block_size, n_embd)`, added to token embeddings | Correct. Cropping during generation limits positions to `block_size`. |
| Residuals and layer norm | Pre-LN residual connections and final layer norm | Correct. |
| Tokenizer | Save/load round trip, vocabulary coverage, unseen characters | Consistent. Vocabulary size 5,006. All Shakespeare characters are covered. WikiText test has 2 missing rare characters and there is no `<UNK>` token. |
| Dataset and batching | Separate train/validation files, dtype selection, batch shape, target shift | Correct. `x = batch[:, :-1]`, `y = batch[:, 1:]`, shape `(B, 64)`. |
| Train/validation separation | Shakespeare train and validation files; WikiText train and validation files | Separate files are used. Validation is used for checkpoint selection. No untouched Shakespeare test split exists. |
| Checkpoint save/load | Keys, model config, optimizer state, standalone loading | Loads correctly. Pretraining checkpoints include optimizer state; fine-tuned and scratch checkpoints contain model config and training config. |
| Optimizer | AdamW initialization and learning rates | Fine-tuning and scratch use fresh AdamW optimizers at lr 0.0001. Pretraining uses lr 0.0003. This matches the documented setup. |
| Baseline fairness | Architecture, tokenizer, data, config, seed, init | Fair. Main difference between fine-tuned and scratch runs is the initial weights. |
| Evaluation reproducibility | Fixed-batch construction, shared batches, sampling seed | Correct. Seed 1234 gives identical batches for both models. Rerun reproduced 1.6560 vs 2.1935 (24.50%). |
| Paths and root execution | Scripts run from project root | Verified. Training and evaluation scripts resolve paths relative to the script file. `build_tokenizer.py` and benchmark scripts use paths relative to the project root. |
| Dependencies | requirements.txt | Missing. Added. |
| Repository hygiene | .gitignore, caches, data, checkpoints | Missing. Added `.gitignore`; added `.gitkeep` for the checkpoints directory. |
| Loss logs | Historical per-iteration loss history | No logs exist for the original runs. Curves are not generated. Logging added for future runs. |

## Changes made

### Code changes

1. **`model.py`**
   - Removed the unused `CharacterTokenizer` import.
   - Removed stale `FIX:` comments and corrected the model class comment from "bigram model" to "Character-level GPT language model".
   - Added a comment documenting the attention-scaling behavior. **No computation or architecture was changed.**

2. **`pretrain.py`**
   - Removed a duplicate `save_checkpoint(... latest_checkpoint.pt ...)` call in the evaluation block.
   - The latest checkpoint is now saved once, after the best-validation-loss update, so its stored `best_val_loss` is consistent.
   - Added CSV loss-history logging to `logs/pretrain_history.csv` via `history.py`.
   - Added one-time history reset for a fresh run (iteration 0); resumed runs append.

3. **`finetune.py`**
   - Added CSV loss-history logging to `logs/finetune_history.csv`.
   - No training logic, architecture, or configuration was changed.

4. **`scratch_baseline.py`**
   - Added CSV loss-history logging to `logs/scratch_history.csv`.
   - Corrected labels that called the scratch run "fine-tuning" and its checkpoint "fine-tuned".
   - No training logic, architecture, or configuration was changed.

5. **`history.py`** (new)
   - Small shared helper for appending evaluation rows to CSV files.

6. **`evaluate_comparison.py`**
   - Renamed internal variables and output labels from "pretrained" to "finetuned" for clarity, since the evaluated checkpoint is `best_finetuned_gpt.pt`.
   - Saves verified evaluation metrics to `results/evaluation_results.json`.
   - Saves generated samples to `results/generated_samples.txt`.
   - Batch generation, seed handling, model evaluation, and loss calculation logic are unchanged.

7. **`benchmark_training.py` and `benchmark_scaling.py`**
   - Added `np.random.seed(42)` before each benchmark run so CPU and MPS runs draw the same batch sequence.
   - Benchmarks were not rerun.

### New files and documentation

- `README.md`: project overview, architecture, datasets, tokenization, training pipelines, results, generated samples, hardware, installation, checkpoint download instructions, reproduction steps, limitations, license scope.
- `LICENSE`: MIT license for the original project source code. It does not cover third-party datasets or artifacts derived from them.
- `EXPERIMENT_REPORT.md`: hypothesis, methodology, results, interpretation, transfer-learning evidence, limitations, future experiments.
- `AUDIT_REPORT.md`: this report.
- `requirements.txt`: PyTorch, NumPy, Matplotlib, and `datasets` (for WikiText download).
- `.gitignore`: excludes virtual environments, Python caches, macOS/editor files, large WikiText files, model checkpoints, and training logs.
- `checkpoints/.gitkeep`: keeps the checkpoints directory present when checkpoints are ignored.
- `results/evaluation_results.json`: verified fixed-batch metrics and checkpoint metadata.
- `results/generated_samples.txt`: verified generated text samples.
- `plots/final_validation_comparison.png`: fixed-batch comparison chart.
- `plots/validation_loss_summary.png`: historical checkpoint loss vs fixed-batch loss chart.
- `plot_results.py`: generates charts from `results/evaluation_results.json` and optional `logs/*.csv` history files. Missing logs are skipped, not invented.

## Verification performed

1. **Compilation check:** `python3 -m py_compile` on all Python files passed.
2. **Device check:** `python3 benchmark_device.py` reported macOS 15.6 arm64, PyTorch 2.12.1, MPS built and available.
3. **Tokenizer/data check:**
   - Vocabulary size is 5,006.
   - All Shakespeare characters are supported.
   - WikiText train + validation characters are supported.
   - WikiText test has 2 characters not in the vocabulary.
4. **Checkpoint check:** loaded all four checkpoints on CPU. Confirmed model config, training config, iterations (pretrained 29,999; fine-tuned 4,000; scratch 4,500), and best losses (1.4177, 1.6591, 2.2018).
5. **Fixed-batch validation evaluation:** reran `python3 evaluate_comparison.py` twice. Both runs produced:
   - Fine-tuned GPT: 1.6560
   - Scratch GPT: 2.1935
   - Fixed validation-batch relative reduction: 24.50% (not independent test performance)
   No checkpoints were modified.
6. **Plot generation:** ran `python3 plot_results.py`. It created the two verified-result charts and skipped the three history curves because the original log files do not exist.
7. **Not rerun:** pretraining, fine-tuning, scratch training, dataset download, tokenizer build, and throughput benchmarks. These were intentionally not rerun to avoid retraining, overwriting checkpoints, and making new unverified benchmark claims.

## Issues flagged for decision

1. **Attention scaling uses `n_embd` instead of `head_size`.**
   - The saved checkpoints were trained with this behavior.
   - Changing it would alter the model outputs and invalidate the current results and checkpoints.
   - It was left unchanged. Correcting it requires retraining and a new comparison.

2. **No independent Tiny Shakespeare test split.**
   - `train.txt` (1,003,854 chars) plus `val.txt` (111,540 chars) equals the complete original 1,115,394-character Tiny Shakespeare text.
   - The split is a contiguous 90/10 cut. Validation was used for checkpoint selection.
   - A true test set requires a fresh held-out split (for example, by play) and retraining. No test set was fabricated.

3. **No historical loss logs.**
   - The original training runs did not save loss histories.
   - Only checkpoint best-validation values and the reported final run-end losses are available.
   - Historical curves were not generated. Logging is now implemented for future runs.

4. **Saved checkpoints are not final-step weights.**
   - `best_finetuned_gpt.pt` is from iteration 4,000 and `best_scratch_gpt.pt` from iteration 4,500.
   - The reported run-end validation losses (1.6408 and 2.1500) belong to the final weights after 5,000 iterations, which were not saved.
   - Decide whether future runs should also save a final checkpoint for evaluation.

5. **Tokenizer construction includes validation characters.**
   - 27 characters that occur only in WikiText validation are in the 5,006-character vocabulary.
   - There is no `<UNK>` token, and two rare WikiText test characters are unsupported.
   - This did not affect Shakespeare coverage, but a stricter setup would build the vocabulary from the pretraining training split only.

6. **Checkpoint distribution and license (resolved for release preparation).**
   - `.gitignore` excludes `checkpoints/*.pt` (about 28 MB total). README now explains how to obtain weights through GitHub Releases and lists file sizes and SHA-256 checksums.
   - An MIT `LICENSE` was added for the original source code. Tiny Shakespeare is public-domain Shakespeare text compiled by Karpathy; WikiText-103 is CC BY-SA 3.0/GFDL and is not redistributed. The tokenizer and pretrained weights were derived from WikiText-103, so review the WikiText-103 terms before redistributing those files.

7. **Automatic pretraining resume.**
   - `pretrain.py` automatically loads `checkpoints/latest_checkpoint.pt` if it exists.
   - Move or delete that file before a fresh run. This behavior was kept to avoid changing the original training workflow.

## Environment note

The local `.venv` does not contain PyTorch; verification used the system Python 3.13.5 with PyTorch 2.12.1. To reproduce in a clean environment, create a new environment and install `requirements.txt` as described in the README.

## GitHub release preparation

- Reviewed `README.md`, `EXPERIMENT_REPORT.md`, and `AUDIT_REPORT.md`. They document the nonstandard attention scaling, validation-based checkpoint selection, absence of an independent test set, tokenizer vocabulary limitations, missing historical training logs, and best-checkpoint iterations versus final training iterations. The 24.50% reduction is labeled as a fixed validation-batch result, not independent test performance.
- Added `LICENSE` (MIT) for the original project code. The license text and README exclude third-party datasets and derived artifacts from its scope. Tiny Shakespeare is tracked as public-domain text with attribution; WikiText-103 is ignored and downloaded from its source.
- Reviewed `.gitignore`. It excludes WikiText-103 files, checkpoints, virtual environments, caches, and logs. Source code, documentation, charts, results JSON, tokenizer config, and Tiny Shakespeare files remain trackable. Verified with `git check-ignore` and `git ls-files --others --exclude-standard`.
- Added a README section on obtaining checkpoints from GitHub Releases, with file sizes and SHA-256 checksums for the three evaluation checkpoints.
- Checked all internal Markdown links, anchors, image paths, and named reproduction scripts. All exist. Training and evaluation were not rerun during this release preparation step.
- Initialized a Git repository on branch `main` with no commits. No files were staged, committed, pushed, or uploaded.
- Remaining pre-publication checks: review the copyright name in `LICENSE`, decide how to handle WikiText-103 license obligations for the tokenizer and pretrained weights, and approve the first commit and release assets.
