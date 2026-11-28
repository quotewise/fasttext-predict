# Copyright (c) 2017-present, Facebook, Inc.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import os
from typing import Literal, overload

import fasttext_pybind as fasttext

EOS = "</s>"
BOW = "<"
EOW = ">"

UnicodeErrors = str  # a codecs error handler name: "strict", "replace", "ignore", ...


def _one_line(text: str) -> str:
    if "\n" in text:
        raise ValueError("predict processes one line at a time (remove '\\n')")
    return text + "\n"


class _FastText:
    """
    A loaded model, returned by load_model(). Do not construct it directly.

    Strings are passed to fastText as UTF-8. Labels and words read back from
    the model are decoded with the on_unicode_error handler (as in
    bytes.decode), since a model can contain bytes that are not valid UTF-8.
    """

    def __init__(self, model_path: str | None = None, args: None = None) -> None:
        self.f = fasttext.fasttext()
        if model_path is not None:
            self.f.loadModel(model_path)
        self._words: list[str] | None = None
        self._labels: list[str] | None = None
        if args is not None:
            raise RuntimeError("args argument is not supported")

    def is_quantized(self) -> bool:
        return self.f.isQuant()

    def get_dimension(self) -> int:
        """Get the dimension (size) of a lookup vector (hidden layer)."""
        return self.f.getDimension()

    def get_word_vector(self, word: str) -> list[float]:
        """Get the vector representation of word, as a list of floats."""
        return self.f.getWordVector(word)

    def get_sentence_vector(self, text: str) -> list[float]:
        """
        Given a string, get a single vector represenation (a list of floats).
        This function assumes to be given a single line of text. We split
        words on whitespace (space, newline, tab, vertical tab) and the
        control characters carriage return, formfeed and the null character.
        """
        return self.f.getSentenceVector(_one_line(text))

    def get_word_id(self, word: str) -> int:
        """
        Given a word, get the word id within the dictionary.
        Returns -1 if word is not in the dictionary.
        """
        return self.f.getWordId(word)

    def get_label_id(self, label: str) -> int:
        """
        Given a label, get the label id within the dictionary.
        Returns -1 if label is not in the dictionary.
        """
        return self.f.getLabelId(label)

    @overload
    def predict(
        self,
        text: str,
        k: int = 1,
        threshold: float = 0.0,
        on_unicode_error: UnicodeErrors = "strict",
    ) -> tuple[tuple[str, ...], tuple[float, ...]]: ...

    @overload
    def predict(
        self,
        text: list[str],
        k: int = 1,
        threshold: float = 0.0,
        on_unicode_error: UnicodeErrors = "strict",
    ) -> tuple[list[list[str]], list[list[float]]]: ...

    def predict(
        self,
        text: str | list[str],
        k: int = 1,
        threshold: float = 0.0,
        on_unicode_error: UnicodeErrors = "strict",
    ) -> (
        tuple[tuple[str, ...], tuple[float, ...]]
        | tuple[list[list[str]], list[list[float]]]
    ):
        """
        Given a string, get a list of labels and a list of
        corresponding probabilities. k controls the number
        of returned labels. A choice of 5, will return the 5
        most probable labels; -1 returns every label. By default
        this returns only the most likely label and probability.
        threshold filters the returned labels by a threshold on
        probability. A choice of 0.5 will return labels with at
        least 0.5 probability. k and threshold will be applied
        together to determine the returned labels.

        This function assumes to be given
        a single line of text. We split words on whitespace (space,
        newline, tab, vertical tab) and the control characters carriage
        return, formfeed and the null character.

        If the model is not supervised, this function will throw a ValueError.

        If given a list of strings, it will return a list of results as usually
        received for a single line of text.
        """
        if isinstance(text, list):
            lines = [_one_line(entry) for entry in text]
            return self.f.multilinePredict(lines, k, threshold, on_unicode_error)
        predictions = self.f.predict(_one_line(text), k, threshold, on_unicode_error)
        probs = tuple(prob for prob, _ in predictions)
        labels = tuple(label for _, label in predictions)
        return labels, probs

    @overload
    def get_words(
        self, include_freq: Literal[False] = False, on_unicode_error: UnicodeErrors = "strict"
    ) -> list[str]: ...

    @overload
    def get_words(
        self, include_freq: Literal[True], on_unicode_error: UnicodeErrors = "strict"
    ) -> tuple[list[str], list[int]]: ...

    def get_words(
        self, include_freq: bool = False, on_unicode_error: UnicodeErrors = "strict"
    ) -> list[str] | tuple[list[str], list[int]]:
        """
        Get the entire list of words of the dictionary optionally
        including the frequency of the individual words. This
        does not include any subwords.
        """
        pair = self.f.getVocab(on_unicode_error)
        return pair if include_freq else pair[0]

    @overload
    def get_labels(
        self, include_freq: Literal[False] = False, on_unicode_error: UnicodeErrors = "strict"
    ) -> list[str]: ...

    @overload
    def get_labels(
        self, include_freq: Literal[True], on_unicode_error: UnicodeErrors = "strict"
    ) -> tuple[list[str], list[int]]: ...

    def get_labels(
        self, include_freq: bool = False, on_unicode_error: UnicodeErrors = "strict"
    ) -> list[str] | tuple[list[str], list[int]]:
        """
        Get the entire list of labels of the dictionary optionally
        including the frequency of the individual labels. Unsupervised
        models use words as labels, which is why get_labels
        will call and return get_words for this type of
        model.
        """
        pair = self.f.getLabels(on_unicode_error)
        # upstream checks args.model; only unsupervised models have no labels
        if not pair[0]:
            if include_freq:
                return self.get_words(True, on_unicode_error)
            return self.get_words(False, on_unicode_error)
        return pair if include_freq else pair[0]

    @property
    def words(self) -> list[str]:
        if self._words is None:
            self._words = self.get_words()
        return self._words

    @property
    def labels(self) -> list[str]:
        if self._labels is None:
            self._labels = self.get_labels()
        return self._labels

    def __getitem__(self, word: str) -> list[float]:
        return self.get_word_vector(word)

    def __contains__(self, word: object) -> bool:
        if not isinstance(word, str):
            return False
        # Ids below nwords are words; labels follow them in the dictionary.
        return 0 <= self.f.getWordId(word) < self.f.getNWords()


def tokenize(text: str) -> list[str]:
    """Given a string of text, tokenize it and return a list of tokens"""
    return fasttext.tokenize(text)


def load_model(path: str | os.PathLike[str]) -> _FastText:
    """Load a model given a filepath and return a model object."""
    return _FastText(model_path=os.fspath(path))
