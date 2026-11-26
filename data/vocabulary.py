"""
Vocabulary builder and tokenizer for DAP-PCF.

Handles:
- Building vocabulary from dataset captions (with frequency threshold)
- Encoding sentences to token indices
- Decoding token indices back to sentences
- Special tokens: <PAD>=0, <SOS>=1, <EOS>=2, <UNK>=3

Usage:
    # Build from captions
    vocab = Vocabulary.build_from_captions(captions_list, min_freq=2)
    vocab.save("vocab/ucf101_dap.json")

    # Load existing
    vocab = Vocabulary.load("vocab/ucf101_dap.json")

    # Encode/decode
    tokens = vocab.encode("a man shoots an arrow")  # [1, 5, 23, 67, 12, 89, 2]
    text = vocab.decode(tokens)                       # "a man shoots an arrow"
"""

import json
import re
from collections import Counter
from pathlib import Path
from typing import List, Optional


# Special token constants
PAD_TOKEN = "<PAD>"
SOS_TOKEN = "<SOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"

PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3


class Vocabulary:
    """
    Vocabulary with word <-> index mappings and encode/decode methods.
    """

    def __init__(self, word2idx: dict, idx2word: dict):
        self.word2idx = word2idx
        self.idx2word = idx2word

    @property
    def size(self) -> int:
        return len(self.word2idx)

    def __len__(self) -> int:
        return self.size

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """
        Simple whitespace + punctuation tokenizer.
        Lowercases, strips punctuation as separate tokens.
        """
        text = text.lower().strip()
        # Insert spaces around punctuation so they become separate tokens
        text = re.sub(r"([.,!?;:\"'()\-/])", r" \1 ", text)
        # Collapse multiple spaces
        text = re.sub(r"\s+", " ", text).strip()
        return text.split()

    @classmethod
    def build_from_captions(cls, captions: List[str], min_freq: int = 2) -> "Vocabulary":
        """
        Build vocabulary from a list of caption strings.

        Args:
            captions: List of caption strings.
            min_freq: Minimum frequency for a word to be included.
                      Words appearing fewer times are mapped to <UNK>.

        Returns:
            Vocabulary instance.
        """
        # Count word frequencies
        counter = Counter()
        for caption in captions:
            tokens = cls._tokenize(caption)
            counter.update(tokens)

        # Build word2idx with special tokens first
        word2idx = {
            PAD_TOKEN: PAD_IDX,
            SOS_TOKEN: SOS_IDX,
            EOS_TOKEN: EOS_IDX,
            UNK_TOKEN: UNK_IDX,
        }

        idx = len(word2idx)
        for word, freq in sorted(counter.items()):
            if freq >= min_freq and word not in word2idx:
                word2idx[word] = idx
                idx += 1

        # Build reverse mapping
        idx2word = {v: k for k, v in word2idx.items()}

        vocab = cls(word2idx, idx2word)

        # Log stats
        total_unique = len(counter)
        included = len(word2idx) - 4  # subtract special tokens
        excluded = total_unique - included
        print(f"[Vocabulary] Built: {vocab.size} tokens "
              f"({included} words + 4 special tokens)")
        print(f"[Vocabulary] {excluded} words excluded (freq < {min_freq})")

        return vocab

    def encode(self, text: str, max_length: Optional[int] = None,
               add_sos: bool = True, add_eos: bool = True) -> List[int]:
        """
        Encode a caption string to a list of token indices.

        Args:
            text: Caption string.
            max_length: If set, pad or truncate to this length.
            add_sos: Prepend <SOS> token.
            add_eos: Append <EOS> token.

        Returns:
            List of integer token indices.
        """
        tokens = self._tokenize(text)
        indices = []

        if add_sos:
            indices.append(SOS_IDX)

        for word in tokens:
            indices.append(self.word2idx.get(word, UNK_IDX))

        if add_eos:
            indices.append(EOS_IDX)

        # Truncate if needed (keep EOS at the end)
        if max_length is not None and len(indices) > max_length:
            indices = indices[:max_length - 1] + [EOS_IDX]

        # Pad if needed
        if max_length is not None and len(indices) < max_length:
            indices += [PAD_IDX] * (max_length - len(indices))

        return indices

    def decode(self, indices: List[int], skip_special: bool = True) -> str:
        """
        Decode a list of token indices back to a string.

        Args:
            indices: List of integer token indices.
            skip_special: If True, omit <PAD>, <SOS>, <EOS> from output.

        Returns:
            Decoded caption string.
        """
        special = {PAD_IDX, SOS_IDX, EOS_IDX}
        words = []
        for idx in indices:
            if isinstance(idx, int):
                token_idx = idx
            else:
                token_idx = idx.item()  # handle torch tensors

            # Stop at EOS
            if token_idx == EOS_IDX:
                break

            if skip_special and token_idx in special:
                continue

            word = self.idx2word.get(token_idx, UNK_TOKEN)
            words.append(word)

        return " ".join(words)

    def save(self, path: str):
        """Save vocabulary to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "word2idx": self.word2idx,
            "size": self.size,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"[Vocabulary] Saved to {path} ({self.size} tokens)")

    @classmethod
    def load(cls, path: str) -> "Vocabulary":
        """Load vocabulary from JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        word2idx = data["word2idx"]
        idx2word = {int(v): k for k, v in word2idx.items()}
        vocab = cls(word2idx, idx2word)
        print(f"[Vocabulary] Loaded from {path} ({vocab.size} tokens)")
        return vocab
