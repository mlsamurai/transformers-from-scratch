import json

from perevod.tokenizer import load_tokenizer

# lesson 1's tokenizer with sixteen tokens instead of sixteen thousand: the same steps in
# the same file format. The ids below hold for every version of tokenizers
TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>", "▁", "t", "o", "m", "r", "e", "a", "d", ".",
          "▁t", "▁to", "▁tom"]
MERGES = [["▁", "t"], ["▁t", "o"], ["▁to", "m"]]


def lesson_1_file(path):
    vocab = {token: token_id for token_id, token in enumerate(TOKENS)}
    special = []
    for token in TOKENS[:4]:
        special.append({"id": vocab[token], "content": token, "single_word": False,
                        "lstrip": False, "rstrip": False, "normalized": False,
                        "special": True})
    steps = [{"type": "Split", "pattern": {"Regex": r" ?\w+| ?[^\w\s]+"},
              "behavior": "Isolated", "invert": False},
             {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "never",
              "split": False}]
    settings = {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": special,
        "normalizer": {"type": "Prepend", "prepend": " "},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": steps},
        "post_processor": None,
        "decoder": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always",
                    "split": False},
        "model": {"type": "BPE", "dropout": None, "unk_token": "<unk>",
                  "continuing_subword_prefix": None, "end_of_word_suffix": None,
                  "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
                  "vocab": vocab, "merges": MERGES},
    }
    path.write_text(json.dumps(settings), encoding="utf-8")
    return path


def test_lesson_1s_tokenizer_gives_the_same_ids(tmp_path):
    tokenizer = load_tokenizer(lesson_1_file(tmp_path / "tokenizer.json"))
    ids = tokenizer.encode("tom read tom. t.").ids
    assert ids == [15, 4, 8, 9, 10, 11, 15, 12, 13, 12]
    assert tokenizer.decode(ids) == "tom read tom. t."
    assert tokenizer.token_to_id("<eos>") == 3
