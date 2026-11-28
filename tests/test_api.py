import pytest

import fasttext
from conftest import load


def test_words_property(any_model):
    _, model, golden = any_model
    assert model.words == golden["words"]
    assert model.words is model.words  # cached


def test_labels_property():
    model = load("sup_softmax.bin")
    assert model.labels == model.get_labels()
    assert model.labels is model.labels


def test_unsupervised_labels_fall_back_to_words(unsup_model):
    _, model, _ = unsup_model
    assert model.get_labels() == model.get_words()
    assert model.get_labels(include_freq=True) == model.get_words(include_freq=True)


def test_contains_and_getitem(any_model):
    _, model, golden = any_model
    for word in golden["words"]:
        assert word in model
    assert "definitely-not-a-word" not in model
    assert "" not in model
    for label in golden["labels"]:
        if label.startswith("__label__"):
            assert label not in model  # labels are not words
    word = golden["words"][1]
    assert model[word] == model.get_word_vector(word)


def test_vector_shapes(any_model):
    _, model, _ = any_model
    dim = model.get_dimension()
    vector = model.get_word_vector("goal")
    assert isinstance(vector, list) and len(vector) == dim
    assert all(isinstance(x, float) for x in vector)
    assert len(model.get_sentence_vector("goal match")) == dim


def test_word_vector_without_subwords_is_zero_for_oov():
    # minn=maxn=0: an out-of-vocabulary word has no rows to average.
    model = load("sup_hs.bin")
    assert not any(model.get_word_vector("unknownword"))
    assert any(model.get_word_vector("goal"))


def test_word_vector_of_a_label_is_oov():
    # A label's id is past the words, and this model has no bucket rows, so
    # using it as a row read past the input matrix (caught under ASan).
    model = load("sup_hs.bin")
    for label in model.get_labels():
        assert not any(model.get_word_vector(label))


def test_word_vector_with_subwords_for_oov():
    assert any(load("sup_softmax.bin").get_word_vector("goals"))


def test_sentence_vector_rejects_newline():
    with pytest.raises(ValueError, match="one line at a time"):
        load("sup_softmax.bin").get_sentence_vector("a\nb")


def test_word_and_label_ids_line_up():
    model = load("sup_softmax.bin")
    for i, word in enumerate(model.get_words()):
        assert model.get_word_id(word) == i
    for i, label in enumerate(model.get_labels()):
        assert model.get_label_id(label) == i


def test_module_constants():
    assert (fasttext.EOS, fasttext.BOW, fasttext.EOW) == ("</s>", "<", ">")

