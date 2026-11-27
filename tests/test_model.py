import torch

from trainer import PRESETS, WeaverTS


def tiny_config():
    return {
        "n_embd": 32,
        "n_head": 4,
        "n_layer": 2,
        "block_size": 16,
        "dropout": 0.0,
    }


def test_all_presets_have_valid_attention_dimensions():
    for preset in PRESETS.values():
        assert preset["n_embd"] % preset["n_head"] == 0


def test_forward_returns_logits_and_loss():
    config = tiny_config()
    model = WeaverTS(vocab_size=48, c=config)
    tokens = torch.randint(0, 48, (2, 8))
    targets = torch.randint(0, 48, (2, 8))

    logits, loss = model(tokens, targets)

    assert logits.shape == (2, 8, 48)
    assert loss is not None
    assert torch.isfinite(loss)


def test_forward_rejects_sequences_longer_than_context():
    model = WeaverTS(vocab_size=32, c=tiny_config())
    tokens = torch.randint(0, 32, (1, 17))

    try:
        model(tokens)
    except ValueError as exc:
        assert "context window" in str(exc)
    else:
        raise AssertionError("Expected an overlong input to be rejected.")
