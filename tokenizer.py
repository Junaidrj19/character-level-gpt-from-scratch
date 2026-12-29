
import json


class CharacterTokenizer:

    def __init__(self, texts):

        # Support either a single string or multiple texts
        if isinstance(texts, str):
            text = texts
        else:
            text = "".join(texts)

        # Build vocabulary
        chars = sorted(set(text))

        self.vocab_size = len(chars)

        self.stoi = {
            ch: i for i, ch in enumerate(chars)
        }

        self.itos = {
            i: ch for i, ch in enumerate(chars)
        }

    def encode(self, text):

        return [
            self.stoi[ch] for ch in text
        ]

    def decode(self, tokens):

        return "".join(
            self.itos[int(i)] for i in tokens
        )

    def save(self, path):

        data = {
            "vocab_size": self.vocab_size,
            "stoi": self.stoi,
            "itos": {
                str(k): v for k, v in self.itos.items()
            }
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)

    @classmethod
    def load(cls, path):

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        tokenizer = cls.__new__(cls)

        tokenizer.stoi = data["stoi"]

        tokenizer.itos = {
            int(k): v for k, v in data["itos"].items()
        }

        tokenizer.vocab_size = data["vocab_size"]

        return tokenizer
