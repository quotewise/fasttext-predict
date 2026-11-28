"""Sanity checks against the real language-identification model (downloaded once)."""

import os
import urllib.request

import pytest

import fasttext

URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz"

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def lid(pytestconfig):
    path = os.path.join(str(pytestconfig.cache.mkdir("models")), "lid.176.ftz")
    if not os.path.exists(path):
        try:
            urllib.request.urlretrieve(URL, path + ".part")
        except OSError as e:
            pytest.skip(f"cannot download lid.176.ftz: {e}")
        os.replace(path + ".part", path)
    return fasttext.load_model(path)


def test_metadata(lid):
    assert lid.get_dimension() == 16
    assert lid.is_quantized()
    assert len(lid.get_labels()) == 176


@pytest.mark.parametrize(
    "text, label",
    [
        ("Fondant au chocolat et tarte aux myrtilles", "__label__fr"),
        ("The quick brown fox jumps over the lazy dog", "__label__en"),
        ("Der schnelle braune Fuchs springt über den faulen Hund", "__label__de"),
        ("El rápido zorro marrón salta sobre el perro perezoso", "__label__es"),
        ("素早い茶色の狐がのろまな犬を飛び越える", "__label__ja"),
    ],
)
def test_known_languages(lid, text, label):
    labels, probs = lid.predict(text)
    assert labels == (label,)
    assert 0.5 < probs[0] <= 1.0
