"""A small, self-contained Unicode character-initialized BPE tokenizer."""
from collections import Counter


class BPETokenizer:
    """Greedy BPE tokenizer trained on the project's own training corpus.

    IDs 0 and 1 are reserved for unknown text and padding-free fallback.
    Base symbols are Unicode code points; learned merges are stored by ID,
    so tokens with identical displayed text remain unambiguous.
    """

    UNK = "<unk>"

    def __init__(self, vocab, merges):
        self.vocab = list(vocab)
        self.merges = [tuple(pair) for pair in merges]
        self.token_to_id = {token: i for i, token in enumerate(self.vocab)}
        self.merge_rank = {(left, right): (rank, new_id)
                           for rank, (left, right, new_id) in enumerate(self.merges)}
        self.unk_id = 0

    @classmethod
    def train(cls, texts, vocab_size=512, min_frequency=2):
        texts = [text for text in texts if text]
        if not texts:
            raise ValueError("BPE training requires at least one non-empty text.")
        if vocab_size < 2:
            raise ValueError("vocab_size must be at least 2.")

        chars = sorted(set("".join(texts)))
        vocab = [cls.UNK] + chars
        char_ids = {char: index + 1 for index, char in enumerate(chars)}
        sequences = [[char_ids[char] for char in text] for text in texts]
        merges = []

        while len(vocab) < vocab_size:
            pair_counts = Counter()
            for sequence in sequences:
                pair_counts.update(zip(sequence, sequence[1:]))
            if not pair_counts:
                break
            pair, frequency = min(
                pair_counts.items(), key=lambda item: (-item[1], item[0])
            )
            if frequency < min_frequency:
                break

            new_id = len(vocab)
            left, right = pair
            vocab.append(vocab[left] + vocab[right])
            merges.append([left, right, new_id])
            updated = []
            for sequence in sequences:
                merged = []
                index = 0
                while index < len(sequence):
                    if (index + 1 < len(sequence)
                            and sequence[index] == left
                            and sequence[index + 1] == right):
                        merged.append(new_id)
                        index += 2
                    else:
                        merged.append(sequence[index])
                        index += 1
                updated.append(merged)
            sequences = updated

        return cls(vocab, merges)

    def encode(self, text):
        ids = [self.token_to_id.get(char, self.unk_id) for char in text]
        while len(ids) > 1:
            best_rank = None
            best_index = None
            best_new_id = None
            for index, pair in enumerate(zip(ids, ids[1:])):
                candidate = self.merge_rank.get(pair)
                if candidate is not None and (
                    best_rank is None or candidate[0] < best_rank
                ):
                    best_rank, best_new_id = candidate
                    best_index = index
            if best_index is None:
                break
            ids[best_index:best_index + 2] = [best_new_id]
        return ids

    def decode(self, ids):
        return "".join(
            "�" if index == self.unk_id else self.vocab[index]
            for index in ids
        )

    def to_dict(self):
        return {"type": "bpe", "vocab": self.vocab, "merges": self.merges}

    @classmethod
    def from_dict(cls, data):
        if data.get("type") != "bpe":
            raise ValueError("Unsupported tokenizer format.")
        return cls(data["vocab"], data["merges"])
