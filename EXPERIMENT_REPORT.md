# Experiment Report: Transfer from WikiText-103 Pretraining to Tiny Shakespeare

## 1. Hypothesis

A small character-level GPT can learn general English character patterns, common word fragments, names, punctuation, and dialogue formatting from WikiText-103. These learned patterns should transfer to Tiny Shakespeare and produce lower validation loss than an identical model trained from random initialization on Tiny Shakespeare alone, using the same training budget and fine-tuning settings.

## 2. Experimental methodology

The experiment has three training runs and one final comparison:

1. **Pretraining:** Train GPT on WikiText-103 raw for 30,000 iterations.
2. **Fine-tuning:** Start from the best pretrained checkpoint and train on Tiny Shakespeare for 5,000 iterations with a lower learning rate.
3. **Scratch baseline:** Train an identical GPT from random initialization on Tiny Shakespeare for 5,000 iterations with the same settings as fine-tuning.
4. **Final comparison:** Evaluate the best-validation checkpoint from each Shakespeare run on 200 identical fixed validation batches. Generate text from both models with the same prompt and sampling seed.

### Fairness controls

The fine-tuned and scratch runs use:

- The same model architecture and parameter count (849,166).
- The same saved 5,006-character tokenizer (`config/tokenizer.json`).
- The same Tiny Shakespeare training file and validation file.
- The same batch size (64), context length (64), iteration count (5,000), learning rate (0.0001), optimizer (fresh AdamW), dropout (0.0), evaluation schedule, and random seed (42).
- The same initialization of data-sampling randomness before training.

The intended difference is only the initial weights: the fine-tuned model starts from the best pretrained checkpoint; the scratch model starts from random initialization.

The fine-tuned model uses a fresh AdamW optimizer. It does not load the pretraining optimizer state.

## 3. Model architecture

| Component | Value |
|---|---:|
| Vocabulary size | 5,006 |
| Embedding dimension | 64 |
| Attention heads | 4 |
| Head size | 16 |
| Transformer layers | 4 |
| Context length | 64 |
| Feed-forward expansion | 4x (64 -> 256 -> 64) |
| Activation | ReLU |
| Layer normalization | Pre-layer-normalization |
| Dropout | 0.0 |
| Total parameters | 849,166 |

The model contains token embeddings, learned positional embeddings, 4 Transformer blocks with causal multi-head self-attention and feed-forward sublayers, a final layer normalization, and a linear output head. Attention uses a lower-triangular causal mask, so tokens cannot attend to future positions.

**Known deviation:** The attention scores are scaled by `n_embd**-0.5` (64^-0.5) instead of `head_size**-0.5` (16^-0.5). All reported results and saved checkpoints were produced with the current code. The scaling was left unchanged during the audit to preserve checkpoint behavior.

## 4. Datasets and tokenization

### WikiText-103 raw

- Source: Hugging Face `Salesforce/wikitext`, `wikitext-103-raw-v1`.
- Splits used: training split for pretraining, validation split for periodic validation and checkpoint selection.
- The test split was not used. Two characters in the test split are absent from the tokenizer vocabulary.
- Local character counts: approximately 540.1 M train, 1.15 M validation, and 1.29 M test.

### Tiny Shakespeare

- Standard Tiny Shakespeare text (1,115,394 characters).
- `train.txt`: first 1,003,854 characters (90%).
- `val.txt`: last 111,540 characters (10%).
- The validation file was used for checkpoint selection and early stopping decisions.

### Tokenization

The tokenizer is built from the sorted set of unique characters in the WikiText-103 training and validation files. It has 5,006 entries. All Tiny Shakespeare characters are covered. No `<UNK>` token exists. The vocabulary includes 27 characters that appear only in the WikiText validation split.

### Independent test split investigation

There is **no untouched Tiny Shakespeare test split** in this project or in the original Tiny Shakespeare text. The original dataset is a single text file. The local training and validation files add up exactly to that single text (1,115,394 characters), and the split is a contiguous 90/10 cut that divides in the middle of a play. The validation portion was already used to choose the reported checkpoints.

Because of this, a valid independent test set cannot be reconstructed without changing the experiment:

- Using part of `val.txt` would reuse validation data used for checkpoint selection.
- Using part of `train.txt` would reuse data used to train both models.
- Proper evaluation requires holding out an untouched portion (for example, entire disjoint plays) before training, then retraining both models. That was not done for this report because it would require retraining and would not evaluate the existing checkpoints.

All reported results are therefore **validation results**, not test results. This limitation is stated in the README.

## 5. Training details

| Setting | Pretraining | Fine-tuning | Scratch baseline |
|---|---:|---:|---:|
| Dataset | WikiText-103 raw train | Tiny Shakespeare train | Tiny Shakespeare train |
| Starting weights | Random | `best_pretrained_gpt.pt` | Random |
| Iterations | 30,000 | 5,000 | 5,000 |
| Batch size | 64 | 64 | 64 |
| Context length | 64 | 64 | 64 |
| Learning rate | 0.0003 | 0.0001 | 0.0001 |
| Optimizer | AdamW | Fresh AdamW | Fresh AdamW |
| Dropout | 0.0 | 0.0 | 0.0 |
| Seed | 42 | 42 | 42 |
| Validation cadence | Every 500 iterations | Every 500 iterations | Every 500 iterations |
| Validation batches per check | 50 random batches | 50 random batches | 50 random batches |
| Saved checkpoint | `best_pretrained_gpt.pt` | `best_finetuned_gpt.pt` | `best_scratch_gpt.pt` |

Hardware: Apple Silicon M4 MacBook Air, PyTorch MPS backend. Training times were not recorded.

Validation during training used 50 newly sampled random batches at each evaluation point. This gives a noisy but cheap estimate for checkpoint selection. Fixed-batch evaluation is used for the final comparison.

## 6. Results

### 6.1 Historical checkpoint-selection losses

These values are stored in the checkpoint files. They were measured with 50 random validation batches (`batch_size=64`, `block_size=64`) at the saved iteration.

| Model | Validation data | Saved iteration | Best validation loss |
|---|---|---:|---:|
| Pretrained GPT | WikiText-103 validation | 29,999 | 1.4177 |
| Pretrained + fine-tuned GPT | Tiny Shakespeare validation | 4,000 | 1.6591 |
| Scratch GPT | Tiny Shakespeare validation | 4,500 | 2.2018 |

The pretraining validation loss (1.4177) is on a different dataset and vocabulary distribution from the Shakespeare losses, so it is not directly comparable to them.

### 6.2 Final run-end losses reported by the training runs

These values were printed by the original training scripts after the final iteration and supplied in the project notes. They are **not stored in the checkpoint files**. They come from a fresh set of 50 random validation batches, so they differ slightly from both the checkpoint-selection losses and the fixed-batch losses.

| Model | Final training loss | Final validation loss |
|---|---:|---:|
| Pretrained + fine-tuned GPT | 1.4444 | 1.6408 |
| Scratch GPT | 2.1287 | 2.1500 |

The original run-end weights were not saved separately. The saved checkpoints are the best-validation checkpoints from iterations 4,000 and 4,500.

### 6.3 Final fixed-batch evaluation

This is the primary comparison. `evaluate_comparison.py` loads `best_finetuned_gpt.pt` and `best_scratch_gpt.pt` and evaluates both on the same 200 batches. The batches are created with NumPy `default_rng(1234)`.

| Evaluation detail | Value |
|---|---:|
| Number of batches | 200 |
| Batch size | 64 |
| Context length | 64 |
| Next-character targets evaluated | 819,200 |
| Validation file | `data/shakespeare/val.txt` (111,540 characters) |
| Random seed | 1234 |

| Model | Fixed-batch validation loss |
|---|---:|
| Pretrained + fine-tuned GPT | **1.6560** |
| Scratch GPT | **2.1935** |
| Absolute loss reduction | 0.5375 |
| Relative loss reduction | **24.50%** |

Relative reduction: `(2.1935 - 1.6560) / 2.1935 * 100 = 24.50%`.

This 24.50% improvement is a fixed validation-batch result. It is not independent test performance, because no untouched Tiny Shakespeare test set exists and the validation split was used for checkpoint selection.

This evaluation was rerun during the audit on the original checkpoints and reproduced the values 1.6560, 2.1935, and 24.50% with the same seed. No retraining was done and no checkpoints were overwritten.

![Final validation comparison](plots/final_validation_comparison.png)

![Recorded vs fixed-batch validation loss](plots/validation_loss_summary.png)

### 6.4 Historical vs final results: why the numbers differ

The project has three related but different kinds of validation measurements:

1. **Best checkpoint-selection loss** (1.6591 fine-tuned, 2.2018 scratch): measured with 50 random batches during training. Used to decide which checkpoint to save.
2. **Run-end loss** (1.6408 fine-tuned, 2.1500 scratch): reported after 5,000 iterations with another 50 random batches. The corresponding weights were not saved.
3. **Final fixed-batch loss** (1.6560 fine-tuned, 2.1935 scratch): loaded from the saved best checkpoints and measured on 200 identical batches. This is the cleanest comparison between the two saved models.

The fine-tuned checkpoint was saved at iteration 4,000, not at iteration 4,999. Therefore its fixed-batch loss differs from the run-end loss of the final model. The random validation batches also cause small fluctuations between measurements.

## 7. Interpretation of results

Both the historical checkpoint comparison and the fixed-batch comparison show lower loss for the model that was pretrained on WikiText-103. All of these values are validation losses, not test losses:

- Fixed-batch validation loss is 1.6560 for the fine-tuned model and 2.1935 for the scratch model.
- The relative reduction is 24.50% (0.5375 loss units).
- The checkpoint-selection losses show a similar gap: 1.6591 vs 2.2018 (a relative reduction of 24.65% between the recorded best values).
- The final run-end validation losses reported by the training logs also show a clear gap: 1.6408 vs 2.1500.

The generated samples give qualitative support. The fine-tuned model produces more play-like speaker labels, character names, and English word fragments. The scratch model produces mostly fragmented character sequences. This is consistent with the loss values, but it is only a visual inspection of one sample per model.

## 8. Evidence of transfer learning

The evidence for transfer is:

1. **Controlled architecture and training budget.** Both Shakespeare models have the same architecture, parameter count, tokenizer, data splits, batch size, context length, iteration count, learning rate, optimizer setup, and seed. The main difference is initialization.
2. **Lower fixed-batch validation loss.** The fine-tuned model reaches 1.6560 vs 2.1935 for the scratch model on identical inputs and targets. This is a 24.50% relative reduction.
3. **Lower training and run-end validation losses.** The reported final values are lower for the fine-tuned model (training 1.4444 vs 2.1287; validation 1.6408 vs 2.1500).
4. **Better generated text structure.** The fine-tuned sample contains recognizable speaker formatting and character names more often than the scratch sample.

Limits of this evidence: one run per condition, one seed, validation-only evaluation, and a small model. The result supports the hypothesis in this setup, but it is not a statistically strong or general claim.

## 9. Experimental limitations

- **No untouched test set.** The Tiny Shakespeare validation split was used for checkpoint selection. The reported comparison is therefore validation performance.
- **Single seed and single run.** There are no repeated runs, confidence intervals, or significance tests.
- **No original loss-history logs.** Per-iteration training and validation losses from the original runs were not saved, so the original loss curves cannot be plotted. Only checkpoint metadata and the reported final values are available.
- **Best checkpoints vs final weights.** The fixed-batch evaluation uses saved best-validation checkpoints (iterations 4,000 and 4,500). Final-step weights after 5,000 iterations were not saved.
- **Noisy checkpoint selection.** Validation during training uses 50 random batches, so the selected checkpoint may not be the true best one.
- **Nonstandard attention scaling.** Attention scores use `n_embd**-0.5` instead of `head_size**-0.5`. This was not changed to keep the existing checkpoints valid.
- **Tokenizer construction includes validation characters.** The vocabulary includes 27 characters that occur only in the WikiText validation split. It also lacks an unknown token, and two rare WikiText test characters are not supported.
- **Small-scale generation evaluation.** The text comparison uses one prompt, one seed, 500 generated tokens, and no temperature or top-k tuning.
- **Hardware reproducibility.** MPS can produce small floating-point differences across PyTorch versions and devices. Exact reproduction of the last decimals is not guaranteed, though the reported fixed-batch losses reproduced to four decimal places during the audit.

## 10. Future experiments

1. **Build a real test set.** Hold out entire plays from Tiny Shakespeare before any training or checkpoint selection. Retrain both models and report test loss.
2. **Run multiple seeds.** Train 3 to 5 seeds per condition and report mean and standard deviation.
3. **Evaluate final and best checkpoints.** Save the final weights as a separate checkpoint and compare both selection strategies.
4. **Use fixed validation batches during training.** This reduces noise in checkpoint selection and makes saved best losses directly comparable with the final evaluation.
5. **Log complete histories.** The updated scripts now save CSV histories, which allows proper training and validation loss curves.
6. **Correct attention scaling and retrain.** Change the scale factor to `head_size**-0.5`, then rerun all experiments to measure the effect.
7. **Improve tokenizer handling.** Build the tokenizer from the pretraining training split only and define an unknown-character rule for unseen characters.
8. **Test optimization and regularization changes.** Add a learning-rate schedule, weight tying, dropout, or a larger model and compare under the same protocol.
9. **Evaluate generation systematically.** Use multiple prompts, temperature and top-k settings, and qualitative or automated scoring, and compare with a bigram/n-gram baseline.
10. **Record benchmark results.** Save CPU and MPS throughput and training times for the target hardware.
