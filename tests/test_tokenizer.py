from tokenizer import BPETokenizer


def test_bpe_round_trip_preserves_training_text():
    samples = ["hello hello", "hello world", "world hello"]
    tokenizer = BPETokenizer.train(samples, vocab_size=64)
    for sample in samples:
        assert tokenizer.decode(tokenizer.encode(sample)) == sample


def test_bpe_learns_merges_and_reduces_repeated_text():
    tokenizer = BPETokenizer.train(["abababab", "abababab"], vocab_size=8)
    encoded = tokenizer.encode("abababab")
    assert len(encoded) < len("abababab")
    assert tokenizer.decode(encoded) == "abababab"


def test_unknown_characters_use_unknown_token():
    tokenizer = BPETokenizer.train(["abcabc"], vocab_size=8)
    encoded = tokenizer.encode("a🙂")
    assert tokenizer.unk_id in encoded
    assert tokenizer.decode(encoded).endswith("�")


def test_tokenizer_serialization_is_stable():
    tokenizer = BPETokenizer.train(["hello hello"], vocab_size=16)
    restored = BPETokenizer.from_dict(tokenizer.to_dict())
    assert restored.encode("hello") == tokenizer.encode("hello")
    assert restored.decode(restored.encode("hello")) == "hello"
