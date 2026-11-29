"""Train WeaverTS causal Transformers with selectable model sizes and CUDA optimizations."""
import argparse
import random
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

from tokenizer import BPETokenizer

# Widths/layers are chosen to keep the largest preset near 25M parameters
# with the included character vocabulary. Exact counts are printed at runtime.
PRESETS = {
    "6m":  {"n_embd": 264, "n_head": 8, "n_layer": 7},
    "10m": {"n_embd": 320, "n_head": 8, "n_layer": 8},
    "15m": {"n_embd": 384, "n_head": 8, "n_layer": 8},
    "20m": {"n_embd": 448, "n_head": 8, "n_layer": 8},
    "25m": {"n_embd": 512, "n_head": 8, "n_layer": 8},
}
DEFAULTS = {
    "block_size": 256, "dropout": 0.10, "batch_size": 8,
    "learning_rate": 3e-4, "weight_decay": 0.1,
    "training_steps": 12000, "eval_interval": 500,
    "eval_iters": 10, "seed": 1337,
}


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c["n_embd"]
        self.heads, self.head_dim = c["n_head"], d // c["n_head"]
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.drop = nn.Dropout(c["dropout"])

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        shape = (b, t, self.heads, self.head_dim)
        q, k, v = [z.view(shape).transpose(1, 2) for z in (q, k, v)]
        if hasattr(F, "scaled_dot_product_attention"):
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True,
                dropout_p=self.drop.p if self.training else 0.0,
            )
        else:
            w = (q @ k.transpose(-2, -1)) * self.head_dim ** -0.5
            mask = torch.tril(torch.ones(t, t, device=x.device, dtype=torch.bool))
            w = w.masked_fill(~mask, float("-inf"))
            y = self.drop(F.softmax(w, dim=-1)) @ v
        y = y.transpose(1, 2).contiguous().view(b, t, d)
        return self.drop(self.proj(y))


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c["n_embd"]
        self.net = nn.Sequential(
            nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d),
            nn.Dropout(c["dropout"]),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(c["n_embd"]), Attention(c)
        self.ln2, self.mlp = nn.LayerNorm(c["n_embd"]), MLP(c)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class WeaverTS(nn.Module):
    def __init__(self, vocab_size, c):
        super().__init__()
        d = c["n_embd"]
        self.config = c
        self.token_embedding = nn.Embedding(vocab_size, d)
        self.position_embedding = nn.Embedding(c["block_size"], d)
        self.drop = nn.Dropout(c["dropout"])
        self.blocks = nn.Sequential(*[Block(c) for _ in range(c["n_layer"])])
        self.final_norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        _, t = idx.shape
        if t > self.config["block_size"]:
            raise ValueError("Input is longer than the configured context window.")
        pos = torch.arange(t, device=idx.device)
        x = self.drop(self.token_embedding(idx) + self.position_embedding(pos))
        logits = self.lm_head(self.final_norm(self.blocks(x)))
        loss = None if targets is None else F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), targets.reshape(-1)
        )
        return logits, loss


def parameter_count(vocab_size, c):
    model = WeaverTS(vocab_size, c)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    del model
    return count


def main():
    p = argparse.ArgumentParser(description="Train a WeaverTS model from scratch.")
    p.add_argument("--data", default="train_data.txt")
    p.add_argument("--output", default="weaverts.pth")
    p.add_argument("--model-size", choices=PRESETS, default="6m",
                   help="Architecture preset: 6m, 10m, 15m, 20m, or 25m.")
    p.add_argument("--steps", type=int, default=DEFAULTS["training_steps"])
    p.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    p.add_argument("--block-size", type=int, default=DEFAULTS["block_size"])
    p.add_argument("--grad-accumulation-steps", type=int, default=1)
    p.add_argument("--eval-interval", type=int, default=DEFAULTS["eval_interval"])
    p.add_argument("--eval-iters", type=int, default=DEFAULTS["eval_iters"])
    p.add_argument("--learning-rate", type=float, default=DEFAULTS["learning_rate"])
    p.add_argument("--dropout", type=float, default=DEFAULTS["dropout"])
    p.add_argument("--tokenizer", choices=("bpe", "char"), default="bpe", help="Tokenizer type.")
    p.add_argument("--vocab-size", type=int, default=512, help="Maximum BPE vocabulary size.")
    p.add_argument("--no-amp", action="store_true", help="Disable CUDA FP16 mixed precision.")
    p.add_argument("--no-fused-optimizer", action="store_true")
    args = p.parse_args()

    if min(args.steps, args.batch_size, args.block_size, args.grad_accumulation_steps,
           args.eval_interval, args.eval_iters) < 1:
        p.error("steps, batch size, block size, accumulation, and evaluation settings must be positive.")
    c = dict(DEFAULTS, **PRESETS[args.model_size])
    c.update(block_size=args.block_size, batch_size=args.batch_size,
             training_steps=args.steps, eval_interval=args.eval_interval,
             eval_iters=args.eval_iters, learning_rate=args.learning_rate,
             dropout=args.dropout, model_size=args.model_size,
             grad_accumulation_steps=args.grad_accumulation_steps)
    if c["n_embd"] % c["n_head"]:
        raise ValueError("Embedding width must be divisible by attention heads.")

    random.seed(c["seed"])
    torch.manual_seed(c["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(c["seed"])
        device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    amp = device.type == "cuda" and not args.no_amp
    print(f"WeaverTS trainer | device={device} | model={args.model_size} | AMP={'FP16' if amp else 'off'}")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        print(f"GPU: {props.name} | VRAM: {props.total_memory / 1024**3:.2f} GiB")

    if args.vocab_size < 2:
        p.error("--vocab-size must be at least 2.")
    raw = Path(args.data).read_text(encoding="utf-8").strip()
    dialogues = [s.strip() for s in raw.split("\n\n") if s.strip()]
    if len(dialogues) < 10:
        raise SystemExit("Need at least 10 dialogues separated by blank lines.")
    random.shuffle(dialogues)
    cut = int(0.9 * len(dialogues))
    train_text = "\n\n".join(dialogues[:cut]) + "\n\n"
    val_text = "\n\n".join(dialogues[cut:]) + "\n\n"
    tokenizer = None
    if args.tokenizer == "bpe":
        tokenizer = BPETokenizer.train([train_text], vocab_size=args.vocab_size)
        encode = tokenizer.encode
        vocab_size = len(tokenizer.vocab)
        tokenizer_data = tokenizer.to_dict()
        chars = None
    else:
        chars = sorted(set(train_text + val_text))
        stoi = {ch: i for i, ch in enumerate(chars)}
        encode = lambda text: [stoi[ch] for ch in text]
        vocab_size = len(chars)
        tokenizer_data = None
    train = torch.tensor(encode(train_text), dtype=torch.long, device=device)
    val = torch.tensor(encode(val_text), dtype=torch.long, device=device)
    if min(len(train), len(val)) <= c["block_size"] + 1:
        raise SystemExit("Encoded train and validation data must each exceed block-size + 1 tokens.")

    offsets = torch.arange(c["block_size"], device=device)
    def batch(source):
        starts = torch.randint(len(source) - c["block_size"] - 1,
                               (c["batch_size"],), device=device)
        positions = starts[:, None] + offsets[None, :]
        return source[positions], source[positions + 1]

    model = WeaverTS(vocab_size, c).to(device)
    n_params = sum(x.numel() for x in model.parameters() if x.requires_grad)
    print(f"Parameters: {n_params:,} ({n_params / 1e6:.2f}M)")
    print(f"Corpus: {len(dialogues)} dialogues | train={len(train):,} tokens | val={len(val):,} tokens")
    print(f"Vocabulary: {vocab_size} {args.tokenizer} tokens | batch={c['batch_size']} | context={c['block_size']} "
          f"| accumulation={c['grad_accumulation_steps']}")

    optimizer_kwargs = {"lr": c["learning_rate"], "weight_decay": c["weight_decay"]}
    if device.type == "cuda" and not args.no_fused_optimizer:
        try:
            optimizer = torch.optim.AdamW(model.parameters(), **optimizer_kwargs, fused=True)
            print("Optimizer: fused AdamW")
        except (TypeError, RuntimeError):
            optimizer = torch.optim.AdamW(model.parameters(), **optimizer_kwargs)
            print("Optimizer: AdamW (fused unavailable)")
    else:
        optimizer = torch.optim.AdamW(model.parameters(), **optimizer_kwargs)
        print("Optimizer: AdamW")
    scaler = torch.amp.GradScaler("cuda", enabled=amp) if device.type == "cuda" else None
    autocast = (lambda: torch.amp.autocast("cuda", dtype=torch.float16, enabled=True)) if amp else nullcontext

    @torch.no_grad()
    def evaluate():
        model.eval()
        results = {}
        for name, source in (("train", train), ("val", val)):
            losses = []
            for _ in range(c["eval_iters"]):
                x, y = batch(source)
                with autocast():
                    _, loss = model(x, y)
                losses.append(loss.float().item())
            results[name] = sum(losses) / len(losses)
        model.train()
        return results

    best_val = float("inf")
    best_state = None
    bad_evaluations = 0
    patience = 8
    started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    model.train()
    for step in range(c["training_steps"]):
        accumulated_loss = 0.0
        for _ in range(c["grad_accumulation_steps"]):
            x, y = batch(train)
            with autocast():
                _, loss = model(x, y)
                scaled_loss = loss / c["grad_accumulation_steps"]
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            accumulated_loss += loss.detach().float().item()
        if scaler is not None:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if step % c["eval_interval"] == 0 or step == c["training_steps"] - 1:
            if device.type == "cuda":
                torch.cuda.synchronize()
            stats = evaluate()
            elapsed = time.perf_counter() - started
            tokens = (step + 1) * c["batch_size"] * c["block_size"] * c["grad_accumulation_steps"]
            rate = tokens / max(elapsed, 1e-9)
            print(f"step {step + 1:5d}/{c['training_steps']} | "
                  f"train {stats['train']:.4f} | val {stats['val']:.4f} | "
                  f"{rate:,.0f} tokens/s | {elapsed:.1f}s")
            if stats["val"] < best_val:
                best_val = stats["val"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad_evaluations = 0
            else:
                bad_evaluations += 1
                if bad_evaluations >= patience:
                    print(f"Early stopping: validation did not improve for {patience} evaluations.")
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    checkpoint = {
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "config": c, "parameter_count": n_params,
        "tokenizer": tokenizer_data, "chars": chars,
        "format_version": 4, "best_validation_loss": best_val,
    }
    torch.save(checkpoint, args.output)
    print(f"Best validation loss: {best_val:.4f}")
    print(f"Checkpoint saved: {args.output}")


if __name__ == "__main__":
    main()
