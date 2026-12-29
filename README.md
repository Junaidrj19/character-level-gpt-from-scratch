# Character-Level GPT: Pretraining and Transfer Learning on WikiText-103 and Tiny Shakespeare

A small character-level GPT language model (849,166 parameters) trained from scratch in PyTorch. The project checks whether **pretraining on WikiText-103 improves fine-tuning on Tiny Shakespeare** compared with training an identical model from random initialization.

## Project overview

This project contains a complete small-scale language modeling pipeline:

1. A character-level tokenizer with a 5,006-token vocabulary.
2. WikiText-103 raw data preparation for pretraining.
3. A Transformer-based GPT model with 4 layers, 4 attention heads, embedding size 64, and context length 64.
4. CPU and Apple Silicon MPS device checks and training benchmarks.
5. Pretraining on WikiText-103 for 30,000 iterations.
6. Fine-tuning the pretrained model on Tiny Shakespeare for 5,000 iterations.
7. Training an identical GPT from random initialization on Tiny Shakespeare for 5,000 iterations (the scratch baseline).
8. A final comparison of both models on 200 identical fixed validation batches.
9. Text generation from both models with the same prompt and sampling seed.

## Motivation and objectives

Training a language model from random weights on a small dataset limits what it can learn. A large corpus such as WikiText-103 gives a model many examples of English character patterns, word fragments, punctuation, and formatting. The hypothesis is that these patterns transfer to a smaller and very different corpus such as Shakespeare plays.

The main objectives:

- Build a clean, readable GPT implementation without external model libraries.
- Keep the fine-tuning and scratch baselines fair: same architecture, data, tokenizer, optimizer settings, and iteration count.
- Measure the effect of pretraining with a fixed-batch validation evaluation.
- Document the results and the limits of the experiment honestly.

## Results at a glance

Final evaluation on 200 identical batches of Tiny Shakespeare validation data:

| Model | Initialization | Validation loss |
|---|---|---:|
| Pretrained + fine-tuned GPT | WikiText-103 pretraining, then Shakespeare fine-tuning | **1.6560** |
| Scratch GPT | Random initialization, trained on Shakespeare only | 2.1935 |

**Relative validation-loss reduction: 24.50%** (absolute difference: 0.5375). This is a fixed validation-batch result, not independent test performance. The batches come from `data/shakespeare/val.txt`, which was also used to select the saved checkpoints.

![Final validation comparison](plots/final_validation_comparison.png)

The historical best-validation losses saved inside the checkpoints are 1.6591 (fine-tuned, iteration 4000) and 2.2018 (scratch, iteration 4500). These values come from 50 randomly sampled batches during training, so they are not directly interchangeable with the final fixed-batch evaluation. See [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md) for the full separation of historical and final results.

## Model architecture

| Hyperparameter | Value |
|---|---:|
| Vocabulary size | 5,006 |
| Embedding dimension (`n_embd`) | 64 |
| Attention heads (`n_head`) | 4 |
| Head size (`n_embd / n_head`) | 16 |
| Transformer layers (`n_layer`) | 4 |
| Context length (`block_size`) | 64 |
| Dropout | 0.0 |
| Parameters | 849,166 |

The model follows the decoder-only GPT design:

1. **Token embeddings** map each character ID to a 64-dimensional vector.
2. **Learned positional embeddings** add position information for positions 0 to 63.
3. **Four Transformer blocks** process the sequence. Each block uses pre-layer-normalization with residual connections:
   - `x = x + self_attention(layer_norm_1(x))`
   - `x = x + feed_forward(layer_norm_2(x))`
4. A **final layer normalization** is applied after the blocks.
5. The **language-model head** projects each 64-dimensional hidden state to 5,006 logits for the next character.

### Transformer block

Each block has two sublayers:

- **Multi-head causal self-attention.** Four parallel heads each have a 16-dimensional key, query, and value projection. Attention scores are normalized with a softmax and masked with a lower-triangular mask, so position `t` can attend only to positions `<= t`. The head outputs are concatenated and passed through a linear projection and dropout.
- **Position-wise feed-forward network.** A linear layer expands 64 to 256 dimensions, followed by ReLU, a linear projection back to 64 dimensions, and dropout.

The model has no tied weights between the input embedding and output head. PyTorch's default biases are used in the linear layers.

> **Audit note:** `Head.forward` scales attention scores by `n_embd**-0.5` (the input width, 64) instead of `head_size**-0.5` (16). This is nonstandard. It is kept unchanged so the existing checkpoints remain valid. Correcting it would change the model behavior and require retraining.

## Datasets

### WikiText-103 raw

- Source: Hugging Face `Salesforce/wikitext`, configuration `wikitext-103-raw-v1`.
- Prepared by `download_dataset.py`, which writes `data/pretraining/train.txt`, `validation.txt`, and `test.txt`.
- Character counts in the local copy: approximately 540.1 M training characters, 1.15 M validation characters, and 1.29 M test characters.
- License: WikiText is distributed under Creative Commons Attribution-ShareAlike. The Hugging Face dataset card lists CC BY-SA 3.0 and GFDL.
- The training data is about 541 MB, so it is **not committed** to the repository. Run `download_dataset.py` to recreate it.
- Training used the training split. Validation-loss checkpoint selection used the validation split. The WikiText test split was not used in the reported experiments.

### Tiny Shakespeare

- Source: the [Tiny Shakespeare text](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt) compiled by Andrej Karpathy from public-domain Shakespeare works (`karpathy/char-rnn`).
- Redistribution: Shakespeare's original works are in the public domain. The text files are included in this repository for reproducibility with attribution. They are not covered by the project's MIT license.
- Total: 1,115,394 characters.
- Local split: `data/shakespeare/train.txt` (1,003,854 characters) and `data/shakespeare/val.txt` (111,540 characters). This is the first 90% and last 10% of the original text, cut at character position `int(0.9 * len(text))`.
- Both files are small enough to keep in the repository (about 1.1 MB total).

**Important limitation:** There is no untouched Tiny Shakespeare test split. The validation split was used to select the saved checkpoints. Both files come from the same single original text. No separate test set was created because any split of the current files would reuse data that was already used for training or checkpoint selection. A proper future test set should hold out entire plays before any training. See [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md) for details.

## Tokenization

`CharacterTokenizer` builds a vocabulary from the sorted set of unique characters in the text. The shared vocabulary is saved in `config/tokenizer.json`.

- Vocabulary size: **5,006 characters**.
- The tokenizer was built from the WikiText-103 training and validation files together.
- All characters in Tiny Shakespeare train and validation are present in the vocabulary. No unknown token is needed for this experiment.
- The tokenizer has no `<UNK>` token. Two rare characters in the WikiText-103 test split are missing from the vocabulary, so that split cannot be encoded directly without adding a fallback rule.
- `dataset.py` stores encoded text in `uint16` arrays for this vocabulary size to reduce memory use.

## Training pipeline

All training scripts use cross-entropy loss on next-character prediction, AdamW with PyTorch default settings, a random seed of 42, and automatic device selection: MPS, then CUDA, then CPU.

### Pretraining on WikiText-103

`pretrain.py`:

| Setting | Value |
|---|---:|
| Dataset | WikiText-103 raw training split |
| Iterations | 30,000 |
| Batch size | 64 |
| Context length | 64 |
| Learning rate | 0.0003 |
| Optimizer | AdamW (fresh optimizer) |
| Dropout | 0.0 |
| Validation evaluation | Every 500 iterations, 50 random batches |
| Seed | 42 |

The script saves `checkpoints/best_pretrained_gpt.pt` when validation loss improves and saves `checkpoints/latest_checkpoint.pt` for resuming. If `latest_checkpoint.pt` exists, the script resumes from it automatically.

### Fine-tuning on Tiny Shakespeare

`finetune.py`:

| Setting | Value |
|---|---:|
| Initial weights | `checkpoints/best_pretrained_gpt.pt` |
| Dataset | Tiny Shakespeare training split |
| Iterations | 5,000 |
| Batch size | 64 |
| Context length | 64 |
| Learning rate | 0.0001 |
| Optimizer | Fresh AdamW (pretraining optimizer state is not loaded) |
| Dropout | 0.0 |
| Validation evaluation | Every 500 iterations, 50 random batches |
| Seed | 42 |

The script saves `checkpoints/best_finetuned_gpt.pt` when validation loss improves.

### Scratch baseline

`scratch_baseline.py` trains an identically sized GPT from random initialization on Tiny Shakespeare. It uses the same shared tokenizer, training and validation files, batch size, context length, learning rate, optimizer, seed, evaluation schedule, and 5,000-iteration budget as `finetune.py`. The only intended difference is the initial weights. The script saves `checkpoints/best_scratch_gpt.pt` when validation loss improves.

## Evaluation

### Fixed-batch comparison

`evaluate_comparison.py` loads both saved best checkpoints and creates **200 identical validation batches** with seed 1234. Each batch has batch size 64 and context length 64, so the evaluation covers 819,200 next-character targets. Both models see exactly the same input and target tensors.

The script also generates 500 new characters from both models with the prompt `ROMEO:` and sampling seed 2026. It saves the metrics to `results/evaluation_results.json` and the samples to `results/generated_samples.txt`.

### Historical vs final results

| Stage | Fine-tuned GPT | Scratch GPT |
|---|---:|---:|
| Best validation loss during training (checkpoint metadata, 50 random batches) | 1.6591 at iteration 4000 | 2.2018 at iteration 4500 |
| Final validation loss reported at end of training (50 random batches) | 1.6408 | 2.1500 |
| Final training loss reported at end of training | 1.4444 | 2.1287 |
| **Final fixed-batch validation loss (200 identical batches)** | **1.6560** | **2.1935** |

The best-validation checkpoints were selected using random validation batches, so their recorded losses are slightly noisy. The fixed-batch evaluation gives both models the same batches and is the primary comparison. The original run-end validation values (1.6408 and 2.1500) were printed by the training scripts and supplied in the project notes, but they are not stored in the checkpoint files. The run-end weights were not saved separately.

## Generated text samples

Both samples use the prompt `ROMEO:`, maximum 500 new tokens, sampling seed 2026, and no temperature or top-k adjustment. Full output is in `results/generated_samples.txt`.

**Pretrained + fine-tuned GPT:**

```text
ROMEO:
No restor regive. Swain, say, which they to lefit him?

GLOUCESTER:
And that Richard I
I fees alour war.
Take he at whom the hear
name; should me afforgetful near you from me,
Commine,
Back would it in the next me, shall
Amongstitle, go have in Marcius,
Wiser I beggainn Richardel's many loar old:
But we come of heaving desire.
This is, my totalen as which would on this neck!

ANGELO:
But there and now he protest.
Made, remogioned to the subjure,
''Tis with, fair
call a last perpeius. Two fray'
```

**Scratch GPT:**

```text
ROMEO:
Sefrer, isre: by.

Lowry saop茶lds.

Thate willficed tho nobingherer ame thader. ickied
Iff thatll grid thast whe at anrm oteh: gron saresh,
greved cod myof's nead yof froy meave wistr,
Bat! wouth itldey aven heames share
y fit fis da gsise aninuink culkinss
An my teaunnce ache kigang, you ar olich wod woze
emerth mave.

Whou my wis ilol, dioth Bengut, berd. noor yough the.

Asthill beve, destavak;
Couche rrothstherst ovo rowined'st' theZou.

IXK:
Nomos, ea, haiomy hy aflac, perrrioay sengerd
t
```

The fine-tuned sample has more play-like speaker formatting, common English words, and character names. The scratch sample has weaker spelling and word structure. These are single samples, not a systematic text-quality evaluation.

## Hardware and performance information

- Training hardware: Apple Silicon M4 MacBook Air, using the PyTorch MPS backend.
- Verification environment during the audit: macOS 15.6 (arm64), Python 3.13.5, PyTorch 2.12.1, MPS built and available.
- No benchmark numbers or training timings were stored for the original runs, so this repository makes no throughput or speedup claims.
- Benchmark utilities are included: `benchmark_device.py` checks MPS support, `benchmark_training.py` compares CPU and MPS training, and `benchmark_scaling.py` tests several batch-size and context-length settings.

## Repository structure

```text
.
├── README.md
├── EXPERIMENT_REPORT.md
├── AUDIT_REPORT.md
├── requirements.txt
├── .gitignore
├── model.py                  # GPT model, attention, blocks, text generation
├── tokenizer.py              # CharacterTokenizer save/load/encode/decode
├── dataset.py                # TextDataset and random batch sampling
├── history.py                # CSV loss-history logging helper
├── build_tokenizer.py        # Builds config/tokenizer.json
├── download_dataset.py       # Downloads WikiText-103 raw
├── inspect_dataset.py        # Prints dataset line and character counts
├── pretrain.py               # WikiText-103 pretraining
├── finetune.py               # Shakespeare fine-tuning from pretrained checkpoint
├── scratch_baseline.py       # Shakespeare training from random initialization
├── evaluate_comparison.py    # Fixed-batch evaluation and sample generation
├── plot_results.py           # Generates charts from verified results/logs
├── benchmark_device.py       # Device and PyTorch information
├── benchmark_training.py     # CPU vs MPS benchmark
├── benchmark_scaling.py      # Batch/context scaling benchmark
├── config/tokenizer.json     # Saved 5,006-character tokenizer
├── data/
│   ├── pretraining/          # WikiText-103 text files (not committed; large)
│   └── shakespeare/          # Tiny Shakespeare train and validation splits (included)
├── checkpoints/              # Model checkpoints (not committed; download from Releases or train locally)
├── results/                  # Verified evaluation JSON and generated samples
├── plots/                    # Generated charts
├── logs/                     # Optional loss-history CSVs from future runs (ignored)
└── LICENSE                   # MIT license for the original project code
```

## Installation

Run commands from the project root.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Tested dependency versions: Python 3.13.5, PyTorch 2.12.1, NumPy 2.5.5, Matplotlib 3.10.9, and `datasets` 5.2.0.

On Apple Silicon, install a PyTorch build with MPS support. The scripts fall back to CUDA or CPU if MPS is unavailable.

## Model checkpoints and how to obtain them

Model weights are binary files and are not stored in ordinary Git commits. Use **GitHub Releases** to distribute them. Download the release assets from the repository's GitHub Releases page and place them in `checkpoints/` with the exact filenames below.

| Release asset | Purpose | Size (bytes) | SHA-256 |
|---|---|---:|---|
| `best_pretrained_gpt.pt` | WikiText-103 pretrained base model (iteration 29,999, best validation loss 1.4177) | 10,573,271 | `9e118a4f91e73720ff530e8fa038cbdee4500a2a01693957b93a20a304694658` |
| `best_finetuned_gpt.pt` | Best fine-tuned Tiny Shakespeare checkpoint (iteration 4,000, best validation loss 1.6591) | 3,700,255 | `56e9fdb74927f5b3fa2c6280b2305be3c650fcad1d586263f5ad48fe3292251d` |
| `best_scratch_gpt.pt` | Best scratch baseline checkpoint (iteration 4,500, best validation loss 2.2018); needed to reproduce the comparison | 3,699,959 | `a22c51651b8e2f8bc3bd1a781214ba0c57369694c7b61153be83012782d763ce` |

`latest_checkpoint.pt` is a pretraining resume file and is not needed for evaluation. After downloading, verify the files from the project root:

```bash
shasum -a 256 checkpoints/best_pretrained_gpt.pt checkpoints/best_finetuned_gpt.pt checkpoints/best_scratch_gpt.pt
```

If no release assets are available, train the models locally with the reproduction steps below. The tokenizer, source code, charts, and verified metrics JSON are stored in the repository; checkpoints are not.

For maintainers: attach the three files above to a GitHub Release. Do not commit them to Git. Review the license notes below before publishing model weights.

## Reproducing the experiments

### 1. Prepare data and tokenizer

```bash
# Downloads WikiText-103 raw into data/pretraining/ (about 541 MB for train)
python3 download_dataset.py

# Builds config/tokenizer.json from WikiText-103 train + validation
python3 build_tokenizer.py
```

The Tiny Shakespeare files are already in `data/shakespeare/`. If you start without checkpoints, you must train them first.

### 2. Train the models

```bash
python3 pretrain.py           # ~30,000 iterations; saves best and latest checkpoints
python3 finetune.py           # 5,000 iterations from best_pretrained_gpt.pt
python3 scratch_baseline.py   # 5,000 iterations from random initialization
python3 evaluate_comparison.py
python3 plot_results.py
```

Important notes:

- `pretrain.py` resumes automatically if `checkpoints/latest_checkpoint.pt` exists. Move or delete that file to start pretraining from the beginning.
- Training scripts overwrite checkpoints with the same filenames. Back up the original checkpoints before rerunning.
- The repository's `.gitignore` excludes `checkpoints/*.pt`. Train locally or get the weights from GitHub Releases as described in [Model checkpoints and how to obtain them](#model-checkpoints-and-how-to-obtain-them).
- `evaluate_comparison.py` needs `checkpoints/best_finetuned_gpt.pt` and `checkpoints/best_scratch_gpt.pt`. With the original checkpoints and seed 1234, it reproduces fixed-batch losses of 1.6560 and 2.1935 and a 24.50% relative reduction.
- `evaluate_comparison.py` was rerun during the audit on the original checkpoints. The training experiments were not rerun during the audit, and no original checkpoints were overwritten.

### 3. Optional benchmarks

```bash
python3 benchmark_device.py
python3 benchmark_training.py
python3 benchmark_scaling.py
```

### 4. Plotting and loss-history logs

`plot_results.py` creates:

- `plots/final_validation_comparison.png`
- `plots/validation_loss_summary.png`
- Training/validation loss curves **only if** the corresponding history files exist in `logs/`.

The original runs did not save per-iteration loss histories. Therefore no historical loss curves are included, and no missing values were invented. The updated training scripts now write `logs/pretrain_history.csv`, `logs/finetune_history.csv`, and `logs/scratch_history.csv` during future runs. Run `plot_results.py` after training to generate those curves.

## Limitations and future improvements

### Limitations

- **No independent test split for Tiny Shakespeare.** The validation split was used for checkpoint selection. The reported results, including the 24.50% reduction, are fixed validation-batch results, not independent test results.
- **Single seed per run.** Both models were trained once with seed 42. No confidence intervals or multi-seed averages are reported.
- **Stochastic validation during training.** Historical best-validation losses use 50 random batches. The final comparison uses 200 fixed batches to avoid that noise.
- **Saved checkpoints are best-validation checkpoints, not final-step weights.** The fixed-batch evaluation loads the best-validation checkpoints; the original run-end losses correspond to the final model weights, which were not saved separately.
- **No original loss-history logs.** Loss curves for the original runs cannot be reconstructed.
- **Nonstandard attention scaling.** Attention scores are scaled by `n_embd**-0.5` instead of `head_size**-0.5`. Fixing this requires retraining and new checkpoints.
- **Tokenizer details.** The vocabulary includes characters from the WikiText validation split (27 characters that are not in the training split), and it has no unknown token. Two rare WikiText test characters are unsupported.
- **Small model and single sample.** The model is small, dropout is disabled, and the generated-text comparison uses one prompt and one sampling seed.

### Future improvements

- Create a true Tiny Shakespeare test split by holding out entire plays before training, then retrain both models and report test loss.
- Train multiple seeds and report mean and standard deviation.
- Save checkpoint metadata for all evaluations and log train/validation histories to CSV (logging support is now in place).
- Use fixed validation batches during training for less noisy checkpoint selection.
- Evaluate both best-validation and final-step checkpoints.
- Correct the attention scaling to `head_size**-0.5`, then retrain and rerun the comparison.
- Build the tokenizer from the pretraining training split only and add an explicit unknown-token strategy.
- Add a learning-rate schedule, weight tying, and regularization experiments (dropout) for better performance.
- Add systematic generation evaluation with temperature and top-k sampling, and compare against a simple bigram or n-gram baseline.
- Record benchmark throughput and training times on the target hardware.

## License and third-party data

The [MIT License](LICENSE) applies only to the original source code in this repository. It does not apply to third-party datasets or to artifacts derived from them.

- **Tiny Shakespeare:** The text comes from William Shakespeare's public-domain works, in the Tiny Shakespeare compilation by Andrej Karpathy (`karpathy/char-rnn`). `data/shakespeare/train.txt` and `data/shakespeare/val.txt` are included for reproducibility with attribution. This project does not claim ownership of the text.
- **WikiText-103:** Distributed by Salesforce under Creative Commons Attribution-ShareAlike (the Hugging Face dataset card lists CC BY-SA 3.0 and GFDL). The raw WikiText-103 files are not redistributed in this repository. `download_dataset.py` fetches them from the source.
- **Derived artifacts:** `config/tokenizer.json` and `checkpoints/best_pretrained_gpt.pt` were built from WikiText-103. Before redistributing them, check the WikiText-103 license terms and provide proper attribution.
