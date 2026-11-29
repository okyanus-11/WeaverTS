# WeaverTS

<p>
  <img src="https://github.com/okyanus-11/WeaverTS/actions/workflows/tests.yml/badge.svg" alt="Tests">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.3%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.3+">
</p>

WeaverTS is a from-scratch causal Transformer training project built with PyTorch. It supports a self-contained, corpus-trained BPE tokenizer by default, an optional legacy character tokenizer, selectable architectures from approximately 6M to 25M parameters, CUDA training optimizations, validation-based early stopping, and checkpoint export for terminal chat.

> **Important:** model capacity is not the same as model quality. The included 98-dialogue sample is only a pipeline smoke test; it is far too small to train a useful general-purpose language model. Larger presets need substantially more high-quality training data.

## Model presets

Choose a preset with `--model-size`:

| Preset | Architecture (width × layers) | Approx. parameters | Intended use |
| --- | ---: | ---: | --- |
| `6m` | 264 × 7 | 6M | Fast tests and iteration |
| `10m` | 320 × 8 | 10M | Small experiments |
| `15m` | 384 × 8 | 15M | Medium experiments |
| `20m` | 448 × 8 | 20M | Larger local experiments |
| `25m` | 512 × 8 | 25M | Largest supported preset |

The exact parameter count depends on the vocabulary and is printed before training. All presets use 8 attention heads, a 4× MLP expansion, tied token/output embeddings, and a configurable context window.

### Hardware guidance

A 25M preset is a supported architecture, not a promise that every batch size and context length will fit every GPU. On a 4GB RTX 2050, start with:

```bash
python trainer.py --model-size 15m --batch-size 4
```

Then try `20m` and `25m` with a micro-batch of 2–4. If CUDA reports an out-of-memory error, lower `--batch-size` or `--block-size`. Gradient accumulation increases the effective batch size without requiring the entire effective batch to fit in VRAM:

```bash
python trainer.py --model-size 25m --batch-size 2 --grad-accumulation-steps 4
```

These are starting points; actual memory use depends on PyTorch, driver, context length, and other applications using the GPU.

## What is optimized

- CUDA FP16 automatic mixed precision (disable with `--no-amp`).
- Fused AdamW when the installed PyTorch build supports it.
- PyTorch scaled dot-product attention when available.
- Training data and random batch indexing are kept on the selected device, avoiding repeated CPU-to-GPU batch transfers.
- Configurable micro-batches and gradient accumulation.
- Configurable evaluation frequency and evaluation batch count.
- Validation-based early stopping; the best validation checkpoint is saved rather than blindly keeping the final step.
- Training throughput reported as tokens per second.
- A Unicode character-initialized BPE tokenizer trained only on the training split; no external tokenizer package or pretrained vocabulary is required.
- Tokenizer metadata is stored in new checkpoints, while the loader remains compatible with older character-level checkpoints.
- TF32 enabled for supported NVIDIA GPUs.
- Existing character-level checkpoint structure remains loadable by `loader.py`.

## Tests

Run the lightweight model tests with:

```bash
python -m pip install pytest
python -m pytest -q
```

The GitHub Actions workflow runs these checks on pushes and pull requests to `main`.

## Files

| File | Purpose |
| --- | --- |
| `trainer.py` | Model definitions, presets, data preparation, training, evaluation, and checkpoint export |
| `loader.py` | Load a BPE or legacy character checkpoint and chat in the terminal |
| `tokenizer.py` | Train, serialize, encode, and decode the self-contained BPE tokenizer |
| `train_data.txt` | Small English/Turkish starter corpus |
| `requirements.txt` | PyTorch dependency |

## Setup

Use Python 3.10+ and PyTorch 2.3+. Install a PyTorch build appropriate for your operating system and NVIDIA driver from the official PyTorch installation selector, then install the project dependency:

```bash
python -m pip install -r requirements.txt
```

Check that PyTorch sees your NVIDIA GPU:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not detected')"
```

## Train

Default 6M model:

```bash
python trainer.py
```

Train the largest preset:

```bash
python trainer.py --model-size 25m --batch-size 2 --grad-accumulation-steps 4
```

Useful options:

```bash
python trainer.py --model-size 10m
python trainer.py --model-size 15m --steps 6000
python trainer.py --model-size 20m --batch-size 4 --block-size 192
python trainer.py --model-size 25m --batch-size 2 --grad-accumulation-steps 4
python trainer.py --eval-interval 250 --eval-iters 5
python trainer.py --data train_data.txt --output experiment.pth
python trainer.py --no-amp
python trainer.py --tokenizer bpe --vocab-size 512
python trainer.py --tokenizer char  # legacy character-level training
```

Run `python trainer.py --help` to see every option.

The trainer shuffles complete dialogue blocks before splitting train and validation data. It does not duplicate the corpus to make it appear larger. If validation loss stops improving for several evaluation rounds, training stops and the best validation checkpoint is saved.

## Chat

```bash
python loader.py
python loader.py --model experiment.pth --temperature 0.8 --top-k 40
```

Type `exit` or `quit` to end the session.

## Data quality and limitations

The included corpus has only 98 dialogues. It is useful for checking that the pipeline runs, but training on it will cause severe overfitting—even with a small model. Increasing the parameter count will not fix this.

For meaningful results:
1. Add a large, diverse, carefully reviewed corpus relevant to the behavior you want.
2. Remove exact and near-duplicate examples.
3. Keep related conversations together when splitting data to reduce leakage.
4. Track validation loss and inspect generated samples on a fixed set of prompts.
5. Compare model sizes using the same dataset, token/context settings, and evaluation prompts.

WeaverTS uses **corpus-trained BPE tokenization by default**. It begins with Unicode characters and learns frequent adjacent-symbol merges from the training split. This is a compact, self-contained subword tokenizer—not byte-level BPE and not the pretrained `tiktoken` vocabulary. The vocabulary size is controlled with `--vocab-size` (default: 512). A 256-token context can therefore represent substantially more text than 256 characters, depending on the learned merges. Use `--tokenizer char` to train a legacy character-level model. New checkpoints store their tokenizer metadata; `loader.py` also continues to load older character-level checkpoints.

WeaverTS is an educational research project, not a production assistant. Generated text can be inaccurate or nonsensical and must not be treated as verified information.

## Dialogue format

Separate conversations with one blank line and keep the `User:` / `Bot:` labels consistent:

```text
User: Hi!
Bot: Hello! What would you like to explore today?

User: What is a transformer?
Bot: A transformer is a neural network architecture that uses attention to process sequences.
```

The tokenizer vocabulary, merge rules, and architecture configuration are saved in each BPE checkpoint and reused by the loader. Legacy character checkpoints continue to use their saved character vocabulary.

## License

MIT. See [LICENSE](LICENSE).
