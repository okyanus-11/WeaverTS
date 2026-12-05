"""Load a WeaverTS checkpoint and chat in the terminal."""
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

from tokenizer import BPETokenizer


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c["n_embd"]
        self.heads, self.head_dim = c["n_head"], d // c["n_head"]
        self.qkv = nn.Linear(d, 3*d, bias=False)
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
        return self.drop(self.proj(y.transpose(1, 2).contiguous().view(b, t, d)))


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c["n_embd"]
        self.net = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(),
                                 nn.Linear(4*d, d), nn.Dropout(c["dropout"]))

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

    def forward(self, idx):
        idx = idx[:, -self.config["block_size"]:]
        pos = torch.arange(idx.size(1), device=idx.device)
        x = self.drop(self.token_embedding(idx) + self.position_embedding(pos))
        return self.lm_head(self.final_norm(self.blocks(x)))


@torch.no_grad()
def generate(model, prompt, encode, decode, device, max_chars, temperature, top_k):
    ids = encode(prompt) or [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    output_ids = []
    for _ in range(max_chars):
        logits = model(idx[:, -model.config["block_size"]:])[:, -1, :]
        logits = logits / max(temperature, 1e-4)
        if top_k > 0:
            k = min(top_k, logits.size(-1))
            cutoff = torch.topk(logits, k).values[:, [-1]]
            logits = logits.masked_fill(logits < cutoff, float("-inf"))
        next_id = torch.multinomial(F.softmax(logits, dim=-1), 1)
        idx = torch.cat((idx, next_id), dim=1)
        output_ids.append(next_id.item())
        generated = decode(output_ids)
        if "\n" in generated and len(output_ids) > 12:
            break
    return decode(output_ids).split("\n", 1)[0].strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="weaverts.pth")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--max-new-tokens", "--max-new-chars", dest="max_new_tokens", type=int, default=240,
                   help="Maximum generated tokens (legacy --max-new-chars alias).")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else
        "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        else "cpu")
    if not Path(args.model).is_file():
        raise SystemExit(f"Checkpoint not found: {args.model}. Run python trainer.py first.")
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
    c = checkpoint["config"]
    tokenizer_data = checkpoint.get("tokenizer")
    if tokenizer_data and tokenizer_data.get("type") == "bpe":
        tokenizer = BPETokenizer.from_dict(tokenizer_data)
        encode, decode = tokenizer.encode, tokenizer.decode
        vocab_size = len(tokenizer.vocab)
        tokenizer_name = "BPE"
    else:
        # Backwards compatibility for format v3 and earlier character checkpoints.
        chars = checkpoint["chars"]
        stoi, itos = {ch:i for i,ch in enumerate(chars)}, {i:ch for i,ch in enumerate(chars)}
        encode = lambda text: [stoi[ch] for ch in text if ch in stoi]
        decode = lambda ids: "".join(itos[i] for i in ids)
        vocab_size = len(chars)
        tokenizer_name = "character-level"
    model = WeaverTS(vocab_size, c)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    print(f"WeaverTS ready | {device} | {checkpoint.get('parameter_count', sum(p.numel() for p in model.parameters())):,} parameters")
    print(f"{tokenizer_name} model. Type 'exit' to quit.\n")
    history = ""
    while True:
        try:
            user = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSession ended.")
            break
        if user.lower() in {"exit", "quit"}:
            print("Session ended.")
            break
        if not user:
            continue
        prompt = history + f"User: {user}\nBot:"
        answer = generate(model, prompt, encode, decode, device,
                          args.max_new_tokens, args.temperature, args.top_k)
        print(f"Bot: {answer}\n")
        history = (prompt + answer + "\n\n")[-c["block_size"]:]


if __name__ == "__main__":
    main()
