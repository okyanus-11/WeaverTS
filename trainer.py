"""Train WeaverTS: a compact character-level causal Transformer."""
import argparse
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

CONFIG = {
    "block_size": 256, "n_embd": 264, "n_head": 8, "n_layer": 7,
    "dropout": 0.10, "batch_size": 16, "learning_rate": 3e-4,
    "weight_decay": 0.1, "training_steps": 12000, "eval_interval": 500,
    "eval_iters": 30, "seed": 1337,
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
            nn.Linear(d, 4*d), nn.GELU(), nn.Linear(4*d, d),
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="train_data.txt")
    p.add_argument("--output", default="weaverts.pth")
    p.add_argument("--steps", type=int, default=CONFIG["training_steps"])
    p.add_argument("--batch-size", type=int, default=CONFIG["batch_size"])
    p.add_argument("--block-size", type=int, default=CONFIG["block_size"])
    args = p.parse_args()
    c = dict(CONFIG, training_steps=args.steps, batch_size=args.batch_size,
             block_size=args.block_size)
    if c["n_embd"] % c["n_head"]:
        raise ValueError("Embedding width must be divisible by attention heads.")

    random.seed(c["seed"])
    torch.manual_seed(c["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(c["seed"])
        device = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"WeaverTS trainer | device={device}")

    raw = Path(args.data).read_text(encoding="utf-8").strip()
    dialogues = [s.strip() for s in raw.split("\n\n") if s.strip()]
    if len(dialogues) < 10:
        raise SystemExit("Need at least 10 dialogues separated by blank lines.")
    random.shuffle(dialogues)
    cut = int(0.9 * len(dialogues))
    train_text = "\n\n".join(dialogues[:cut]) + "\n\n"
    val_text = "\n\n".join(dialogues[cut:]) + "\n\n"
    chars = sorted(set(train_text + val_text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    encode = lambda s: [stoi[ch] for ch in s]
    train = torch.tensor(encode(train_text), dtype=torch.long)
    val = torch.tensor(encode(val_text), dtype=torch.long)
    if min(len(train), len(val)) <= c["block_size"] + 1:
        raise SystemExit("Train and validation text must each exceed block-size + 1 characters.")

    def batch(source):
        starts = torch.randint(len(source) - c["block_size"] - 1, (c["batch_size"],))
        x = torch.stack([source[i:i+c["block_size"]] for i in starts]).to(device)
        y = torch.stack([source[i+1:i+c["block_size"]+1] for i in starts]).to(device)
        return x, y

    model = WeaverTS(len(chars), c).to(device)
    n_params = sum(x.numel() for x in model.parameters() if x.requires_grad)
    print(f"Parameters: {n_params:,} ({n_params/1e6:.2f}M)")
    print(f"Dialogues: {len(dialogues)} | train: {cut} | validation: {len(dialogues)-cut}")
    print(f"Vocabulary: {len(chars)} characters | train chars: {len(train):,} | val chars: {len(val):,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=c["learning_rate"],
                                  weight_decay=c["weight_decay"])
    amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    @torch.no_grad()
    def evaluate():
        model.eval()
        result = {}
        for name, source in (("train", train), ("val", val)):
            losses = []
            for _ in range(c["eval_iters"]):
                x, y = batch(source)
                with torch.cuda.amp.autocast(enabled=amp):
                    _, loss = model(x, y)
                losses.append(loss.item())
            result[name] = sum(losses) / len(losses)
        model.train()
        return result

    started = time.time()
    model.train()
    for step in range(c["training_steps"]):
        x, y = batch(train)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp):
            _, loss = model(x, y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        if step % c["eval_interval"] == 0 or step == c["training_steps"] - 1:
            stats = evaluate()
            print(f"step {step:5d}/{c['training_steps']} | train {stats['train']:.4f} "
                  f"| val {stats['val']:.4f} | {time.time()-started:.1f}s")

    checkpoint = {
        "model_state_dict": model.cpu().state_dict(),
        "chars": chars, "config": c, "parameter_count": n_params,
        "format_version": 2,
    }
    torch.save(checkpoint, args.output)
    print(f"Checkpoint saved: {args.output}")


if __name__ == "__main__":
    main()
