# BERT masked language modeling on C4

Train a two-layer Transformer encoder from scratch on English C4 with PyTorch. The [training notebook](bert-length512-d680-2xt4.ipynb) uses the `bert-base-uncased` tokenizer, groups WordPiece continuations for masking, and shares the input embedding matrix with the prediction head. Only selected positions are projected onto the vocabulary.

## Run the notebook

1. **Kaggle** — Import the notebook, enable Internet access for the initial download, and select a GPU accelerator. The code uses all visible GPUs with `DataParallel` when more than one is present. For a local Python environment, install the dependencies and start JupyterLab with the commands below.
2. **Choose the run size before running the first cell.** It starts building caches immediately. For a quick check, use the smaller settings below and a fresh working directory.
3. **Run all cells in order.** The final cell starts training. Look for an evaluation line and a saved checkpoint at the last step of the quick check.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab bert-length512-d680-2xt4.ipynb
```

### Quick check

Change these values in the first cell. In the same cell, replace `val_batches = build_val_batches(val_dataset)` with `val_batches = build_val_batches(val_dataset, n_windows=8, batch_size=BATCH_SIZE)`. The validation batch size otherwise defaults to 128 independently of the training batch size.

```python
MAX_C4_DOCS = 100
MAX_VAL_DOCS = 30
BATCH_SIZE = 2
NUM_WORKERS = 0
TOTAL_STEPS = 4
WARMUP_STEPS = 1
LOG_EVERY = 1
EVAL_EVERY = 2
SAVE_EVERY = 4
```

Use a separate checkpoint directory for the full run. If memory is limited, reduce both training and validation batch sizes. The full configuration requires substantial RAM, disk space and GPU time.

## Default experiment

| Setting | Value |
| --- | --- |
| Corpus | `allenai/c4`, English, up to 900,000 training and 60,000 validation documents |
| Input | 512 tokens, including `[CLS]` and a final `[SEP]`, packed without overlap |
| Masking | Up to 77 target tokens per window, with 80% masked, 10% random and 10% unchanged in expectation |
| Encoder | 2 post-LayerNorm blocks, 4 attention heads, hidden and feed-forward widths of 680 |
| Parameters | 27,161,842 with a 30,522-token vocabulary |
| Training | Global batch size 128, 100,000 steps, CUDA mixed precision when available |
| Optimizer | AdamW, 5,000 warmup steps to 0.0006, cosine decay to 0.00003 |
| Validation | Up to 4,000 fixed windows every 2,000 steps, seed 42 |

## Outputs and resuming

- `tok_cache_bertatt/` contains packed training and validation arrays and their metadata. Set `PREBUILT_CACHE_DIR` to reuse compatible caches.
- `logs_bertatt/train_log.jsonl` records training and validation metrics. Throughput counts selected target tokens. The reported `ppl` is the exponential of the capped masked-token loss. The three accuracy buckets use token ID ranges, without measuring corpus frequencies.
- `checkpoints_bertatt/` keeps the latest checkpoint, saved every 25,000 steps and at the end of training. Rerunning the notebook resumes the model, optimizer, gradient scaler and step. Data-loader position and random number generator states are not restored. Only load checkpoints you trust.

This repository contains training code. It includes no C4 data, pretrained weights or benchmark results.
