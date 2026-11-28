"""Every API method against outputs recorded from the official fasttext build."""

import pytest

import fasttext
from conftest import GOLDEN, VEC_TOL

PREDICT_CASES = {"k1": (1, 0.0), "k3": (3, 0.0), "kall": (-1, 0.0), "k3_t0.2": (3, 0.2)}


def test_dimension_and_quantized(any_model):
    _, model, golden = any_model
    assert model.get_dimension() == golden["dimension"]
    assert model.is_quantized() is golden["is_quantized"]


def test_words_and_labels(any_model):
    _, model, golden = any_model
    words, wfreq = model.get_words(include_freq=True, on_unicode_error="replace")
    labels, lfreq = model.get_labels(include_freq=True, on_unicode_error="replace")
    assert words == golden["words"]
    assert wfreq == golden["word_freq"]
    assert labels == golden["labels"]
    assert lfreq == golden["label_freq"]


def test_ids(any_model):
    _, model, golden = any_model
    assert {w: model.get_word_id(w) for w in golden["word_ids"]} == golden["word_ids"]
    assert {l: model.get_label_id(l) for l in golden["label_ids"]} == golden["label_ids"]


def test_word_vectors(any_model):
    _, model, golden = any_model
    for word, expected in golden["word_vectors"].items():
        if word.startswith("__label__"):
            continue  # official uses the label's id as an input row (a bucket row, or out of bounds)
        assert model.get_word_vector(word) == pytest.approx(expected, **VEC_TOL), word


def test_sentence_vectors(any_model):
    _, model, golden = any_model
    for text, expected in golden["sentence_vectors"].items():
        assert model.get_sentence_vector(text) == pytest.approx(expected, **VEC_TOL), text


# Official predict() returns exp(sum of log(p + 1e-5)); this package returns
# the exact probability. With softmax/ova/ns that is official - 1e-5. With
# hierarchical softmax it is a product over the tree path of (p_i + 1e-5),
# so the gap is at most depth * 1e-5, and official drops labels below 1e-5.
HIERARCHICAL = {"sup_hs.bin"}


@pytest.mark.parametrize("case", sorted(PREDICT_CASES))
def test_predict(sup_model, case):
    name, model, golden = sup_model
    k, threshold = PREDICT_CASES[case]
    for text, cases in golden["predict"].items():
        labels, probs = model.predict(
            text, k=k, threshold=threshold, on_unicode_error="replace"
        )
        want_labels = [label for label, _ in cases[case]]
        want_probs = [p for _, p in cases[case]]
        if name in HIERARCHICAL:
            # Below ~1e-4 official values are offset noise (ties at 1.00001e-5,
            # or dropped), so only meaningful labels keep their order.
            n = sum(p > 1e-4 for p in want_probs)
            assert list(labels[:n]) == want_labels[:n], text
            assert list(probs[:n]) == pytest.approx(want_probs[:n], abs=5e-5), text
            assert all(p < 1e-4 for p in probs[n:]), text
        else:
            assert list(labels) == want_labels, text
            assert list(probs) == pytest.approx([p - 1e-5 for p in want_probs], abs=1e-6), text


def test_tokenize():
    for text, expected in GOLDEN["tokenize"].items():
        assert fasttext.tokenize(text) == expected, repr(text)
