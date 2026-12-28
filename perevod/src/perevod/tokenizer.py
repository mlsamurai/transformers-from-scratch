import json
from pathlib import Path

from tokenizers import Tokenizer

# where lesson 1's tokenizer splits a text, with spaces and with ▁ in their place
SPACES = r" ?\w+| ?[^\w\s]+"
MARKS = r"▁?\w+|▁?[^\w\s▁]+"


def load_tokenizer(path):
    """The tokenizer of a tokenizer.json, ready to encode and decode."""
    if not hasattr(Tokenizer, "compile"):  # before tokenizers 1.0 one object did it all
        return Tokenizer.from_file(str(path))
    # From 1.0 on, Tokenizer is for editing, and compile() makes the object that encodes.
    # It also writes ▁ for spaces before it splits the text, not after, and doesn't load a
    # file with the steps in the old order. Lesson 1's tokenizer is such a file: its steps
    # change places, and its pattern looks for ▁ instead of a space. The tokens stay the
    # same for every text that has no ▁ of its own
    settings = json.loads(Path(path).read_text(encoding="utf-8"))
    steps = (settings.get("pre_tokenizer") or {}).get("pretokenizers", [])
    types = [step["type"] for step in steps]
    if types == ["Split", "Metaspace"] and steps[0]["pattern"] == {"Regex": SPACES}:
        steps[0]["pattern"] = {"Regex": MARKS}
        steps.reverse()
    return Tokenizer.from_str(json.dumps(settings)).compile()
