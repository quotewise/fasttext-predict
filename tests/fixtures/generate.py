"""Regenerate the test fixtures with the official fasttext build.

Trains tiny models covering every loss, quantization/pruning, unsupervised
models, word n-grams and subwords, then records the official outputs of every
API method in golden.json. The tests compare this package against those.

Run it in an isolated environment, not the project venv (it needs numpy and
the official bindings, which also install a module named ``fasttext``):

    uv venv /tmp/ftref && VIRTUAL_ENV=/tmp/ftref uv pip install fasttext-wheel 'numpy<2'
    /tmp/ftref/bin/python -I tests/fixtures/generate.py

numpy<2 because fasttext-wheel's predict() uses np.array(copy=False).
"""

import json
import os
import random
import sys
import tempfile

import fasttext

HERE = os.path.dirname(os.path.abspath(__file__))

LABELS = ["sport", "food", "tech", "music"]
TOPIC_WORDS = {
    "sport": "goal match team score ball coach league stadium".split(),
    "food": "bread cheese café crème soup pasta naïve 寿司".split(),
    "tech": "code server kernel bug compile python laptop デバッグ".split(),
    "music": "guitar song drum chord melody piano tempo opera".split(),
}
SHARED_WORDS = "the a and of to in is it with on".split()

COMMON = {"dim": 8, "bucket": 500, "thread": 1, "verbose": 0}

# Inputs the golden outputs are recorded for.
TEXTS = [
    "goal match team score",
    "bread cheese café soup",
    "the code has a bug in the kernel",
    "guitar and piano with a drum",
    "unknownword anotherunknown",
    "寿司 and デバッグ",
    "",
    "   ",
    "__label__food bread",
    "mixed goal bread code guitar",
]
WORDS = ["goal", "café", "寿司", "unknownword", "goa", "", "</s>", "__label__food"]
LABEL_PROBES = ["__label__food", "__label__nope", "food"]
TOKENIZE = TEXTS + ["two\nlines here\n", "tab\tsep\x0bvt\x0cff\rcr\x00nul end"]


def corpus_lines(rng, n, labelled=True):
    for _ in range(n):
        label = rng.choice(LABELS)
        words = [
            rng.choice(TOPIC_WORDS[label]) if rng.random() < 0.7 else rng.choice(SHARED_WORDS)
            for _ in range(rng.randint(3, 9))
        ]
        prefix = f"__label__{label} " if labelled else ""
        yield prefix + " ".join(words)


def write_corpus(path, labelled=True, n=1500):
    rng = random.Random(1234)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(corpus_lines(rng, n, labelled)) + "\n")


def write_badutf8_corpus(path):
    rng = random.Random(99)
    with open(path, "wb") as f:
        for _ in range(300):
            if rng.random() < 0.5:
                f.write(b"__label__ok goal match team\n")
            else:
                f.write(b"__label__bad\xffbyte bread cheese soup\n")


def raw_predict(model, text, k, threshold):
    # The binding, not model.predict(): official predict() post-processes with numpy.
    return [[label, prob] for prob, label in model.f.predict(text + "\n", k, threshold, "replace")]


def record(model):
    words, wfreq = model.get_words(include_freq=True, on_unicode_error="replace")
    labels, lfreq = model.get_labels(include_freq=True, on_unicode_error="replace")
    out = {
        "dimension": model.get_dimension(),
        "is_quantized": model.is_quantized(),
        "words": list(words),
        "word_freq": [int(x) for x in wfreq],
        "labels": list(labels),
        "label_freq": [int(x) for x in lfreq],
        "word_ids": {w: model.get_word_id(w) for w in WORDS},
        "label_ids": {l: model.get_label_id(l) for l in LABEL_PROBES},
        "word_vectors": {w: [float(x) for x in model.get_word_vector(w)] for w in WORDS},
        "sentence_vectors": {t: [float(x) for x in model.get_sentence_vector(t)] for t in TEXTS},
    }
    if model.f.getArgs().model == fasttext.FastText.model_name.supervised:
        out["predict"] = {
            t: {
                "k1": raw_predict(model, t, 1, 0.0),
                "k3": raw_predict(model, t, 3, 0.0),
                "kall": raw_predict(model, t, -1, 0.0),
                "k3_t0.2": raw_predict(model, t, 3, 0.2),
            }
            for t in TEXTS
        }
    return out


def main():
    tmp = tempfile.mkdtemp()
    sup = os.path.join(tmp, "sup.txt")
    unsup = os.path.join(tmp, "unsup.txt")
    bad = os.path.join(tmp, "bad.txt")
    write_corpus(sup)
    write_corpus(unsup, labelled=False)
    write_badutf8_corpus(bad)

    sup_args = dict(COMMON, input=sup, epoch=25, lr=0.5)
    models = {
        "sup_softmax.bin": fasttext.train_supervised(
            loss="softmax", wordNgrams=2, minn=2, maxn=4, **sup_args
        ),
        "sup_hs.bin": fasttext.train_supervised(loss="hs", **sup_args),
        "sup_ova.bin": fasttext.train_supervised(loss="ova", minn=2, maxn=3, **sup_args),
        "sup_ns.bin": fasttext.train_supervised(loss="ns", neg=3, **sup_args),
        "unsup_skipgram.bin": fasttext.train_unsupervised(
            input=unsup, model="skipgram", loss="ns", minCount=1, minn=2, maxn=4, epoch=5,
            **COMMON,
        ),
        "unsup_cbow.bin": fasttext.train_unsupervised(
            input=unsup, model="cbow", loss="hs", minCount=1, minn=3, maxn=5, epoch=5, **COMMON
        ),
        "sup_badutf8.bin": fasttext.train_supervised(input=bad, epoch=5, **COMMON),
    }
    quant = fasttext.train_supervised(loss="softmax", wordNgrams=2, minn=2, maxn=4, **sup_args)
    # qout needs >= 256 output rows (we have 4 labels); input quantization + qnorm + pruning is covered.
    quant.quantize(input=sup, qnorm=True, cutoff=300, retrain=False, dsub=2)
    models["sup_quant.ftz"] = quant

    golden = {
        "tokenize": {t: fasttext.tokenize(t) for t in TOKENIZE},
        "models": {},
    }
    for name, model in models.items():
        path = os.path.join(HERE, name)
        model.save_model(path)
        # Record from the saved file, which is what the tests load.
        golden["models"][name] = record(fasttext.load_model(path))
        print(f"{name}: {os.path.getsize(path)} bytes", file=sys.stderr)

    with open(os.path.join(HERE, "golden.json"), "w", encoding="utf-8") as f:
        json.dump(golden, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
