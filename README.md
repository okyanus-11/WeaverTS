# WeaverTS

A from-scratch, character-level causal Transformer built with PyTorch. WeaverTS preserves the original `User:` / `Bot:` dialogue workflow: train from `train_data.txt`, save a checkpoint, then chat with it in the terminal.

> Educational project, not a production assistant. The included corpus is a starter sample for testing the pipeline; it is far too small to make a 6M-parameter model broadly knowledgeable or reliable.

## What it does

- Character-level next-character prediction with a causal Transformer.
- Approximately **6 million trainable parameters** (approximately 6 million with the included vocabulary).
- 256-character context, 7 Transformer blocks, 8 attention heads, 264-dimensional embeddings.
- Fused scaled dot-product attention when supported by PyTorch.
- Tied token/output embeddings.
- Dialogue-level train/validation split; no artificial corpus duplication.
- Reproducible shuffling, validation-loss reporting, gradient clipping, and CUDA mixed precision.
- Checkpoints include model weights, vocabulary, and architecture configuration.
- Temperature and top-k sampling during generation.

## Files

| File | Purpose |
| --- | --- |
| `trainer.py` | Model definition, data preparation, training, evaluation, checkpoint export |
| `loader.py` | Load a checkpoint and start interactive chat |
| `train_data.txt` | Sample English and Turkish dialogue corpus |
| `requirements.txt` | Python dependency |

## Setup

Use Python 3.10+ and PyTorch 2.0+. Install a PyTorch build suitable for your OS/GPU from the official PyTorch installation selector, then:

```bash
python -m pip install -r requirements.txt
```

## Train

```bash
python trainer.py
```

Default: 12,000 steps, batch size 16, context length 256, output `weaverts.pth`.

Options:

```bash
python trainer.py --steps 2000
python trainer.py --batch-size 8
python trainer.py --block-size 128
python trainer.py --data train_data.txt --output experiment.pth
```

## Chat

```bash
python loader.py
python loader.py --model experiment.pth --temperature 0.8 --top-k 40
```

Type `exit` or `quit` to end the session.

## Architecture

| Setting | Value |
| --- | ---: |
| Tokenization | Character-level |
| Context | 256 characters |
| Embedding width | 264 |
| Transformer blocks | 7 |
| Attention heads | 8 |
| MLP width | 4 × embedding width |
| Dropout | 0.10 |
| Parameters with included vocabulary | approximately 6 million |

The exact count changes with the character vocabulary. A 256-token context means about 256 characters here, not 256 words.

## Data quality matters

A larger parameter count does not guarantee better answers. The included 98 dialogues are a small smoke-test corpus. Training a 6M model only on this data will overfit and produce repetitive or inaccurate text. For meaningful results, expand it with many thousands of varied, carefully checked examples, remove duplicates, preserve a held-out evaluation set, and compare generations using the same prompts after each run. Never treat generated answers as verified facts.

### Format

Separate conversations with one blank line:

```text
User: Hi!
Bot: Hello! What would you like to explore today?

User: What is a transformer?
Bot: A transformer is a neural network architecture that uses attention to process relationships in sequences.
```

Keep the `User:` and `Bot:` labels consistent. The vocabulary used during training is saved inside the checkpoint and reused by the loader.

## License

MIT. See [LICENSE](LICENSE).
