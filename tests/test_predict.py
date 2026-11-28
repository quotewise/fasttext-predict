import pytest

from conftest import load

TEXTS = ["goal match team score", "bread cheese café soup", "unknownword", ""]


def test_list_matches_single(sup_model):
    _, model, _ = sup_model
    labels, probs = model.predict(TEXTS, k=2, on_unicode_error="replace")
    assert len(labels) == len(probs) == len(TEXTS)
    for text, got_labels, got_probs in zip(TEXTS, labels, probs):
        want_labels, want_probs = model.predict(text, k=2, on_unicode_error="replace")
        assert list(got_labels) == list(want_labels)
        assert list(got_probs) == list(want_probs)


def test_list_lengths_other_than_two():
    # Regression: list predict once unpacked a labels-only list into (labels, probs).
    model = load("sup_softmax.bin")
    for n in (1, 3, 5):
        labels, probs = model.predict(TEXTS[:1] * n)
        assert len(labels) == len(probs) == n
        assert all(isinstance(p, float) for row in probs for p in row)


def test_empty_list():
    assert load("sup_softmax.bin").predict([]) == ([], [])


def test_k_all_returns_every_label(sup_model):
    # Upstream dropped labels under 1e-5 on hierarchical softmax even at threshold 0.
    _, model, _ = sup_model
    for text in TEXTS:
        labels, _ = model.predict(text, k=-1, on_unicode_error="replace")
        assert sorted(labels) == sorted(model.get_labels(on_unicode_error="replace"))


def test_probabilities_are_probabilities(sup_model):
    # Upstream added 1e-5 to every probability, so confident ones exceeded 1.
    _, model, _ = sup_model
    for text in TEXTS + ["goal match team score"]:
        _, probs = model.predict(text, k=-1, on_unicode_error="replace")
        assert all(0.0 <= p <= 1.0 for p in probs)


@pytest.mark.parametrize("name", ["sup_softmax.bin", "sup_hs.bin", "sup_quant.ftz"])
def test_distributions_sum_to_one(name):
    # softmax and hierarchical softmax give a distribution over labels
    # (one-vs-all and negative sampling are independent sigmoids).
    model = load(name)
    for text in TEXTS:
        _, probs = model.predict(text, k=-1)
        assert sum(probs) == pytest.approx(1.0, abs=1e-5)


def test_confident_prediction_is_at_most_one():
    _, probs = load("sup_softmax.bin").predict("goal match team score")
    assert 0.999 < probs[0] <= 1.0


@pytest.mark.parametrize("k", [0, -2])
def test_invalid_k_raises(k):
    with pytest.raises(ValueError):
        load("sup_softmax.bin").predict("goal", k=k)


def test_threshold_filters():
    model = load("sup_softmax.bin")
    _, probs = model.predict("mixed goal bread code guitar", k=-1, threshold=0.2)
    assert all(p >= 0.2 for p in probs)
    assert model.predict("goal", k=-1, threshold=1.5) == ((), ())


@pytest.mark.parametrize("text", ["two\nlines", ["ok", "bad\nline"]])
def test_newline_raises(text):
    with pytest.raises(ValueError, match="one line at a time"):
        load("sup_softmax.bin").predict(text)


def test_results_sorted_by_probability(sup_model):
    _, model, _ = sup_model
    _, probs = model.predict("mixed goal bread code guitar", k=-1, on_unicode_error="replace")
    assert list(probs) == sorted(probs, reverse=True)


def test_unicode_error_handling():
    model = load("sup_badutf8.bin")
    with pytest.raises(UnicodeDecodeError):
        model.get_labels()
    with pytest.raises(UnicodeDecodeError):
        model.predict("bread cheese soup", k=-1)
    labels, _ = model.predict("bread cheese soup", k=-1, on_unicode_error="replace")
    assert "__label__bad�byte" in labels
    labels, _ = model.predict(["bread cheese soup"], k=-1, on_unicode_error="ignore")
    assert "__label__badbyte" in labels[0]
