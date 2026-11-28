import sys
import sysconfig
from concurrent.futures import ThreadPoolExecutor

import pytest

import fasttext
from conftest import MODELS, SUPERVISED, load

TEXTS = [
    f"{a} {b} {c}"
    for a in ("goal", "bread", "code", "guitar", "unknown")
    for b in ("match", "cheese", "kernel", "song", "café")
    for c in ("team", "soup", "bug", "drum", "寿司")
]
# Above the 150-byte threshold where single calls release the GIL.
TEXTS += [" ".join(TEXTS[i : i + 15]) for i in range(0, 125, 15)]


def run_all(name):
    model = load(name)
    out = [model.get_sentence_vector(t) for t in TEXTS]
    out += [model.get_word_vector(t.split()[0]) for t in TEXTS]
    out.append(fasttext.tokenize(TEXTS[-1]))
    if name in SUPERVISED:
        out += [model.predict(t, k=2, on_unicode_error="replace") for t in TEXTS]
        out.append(model.predict(TEXTS, k=-1, on_unicode_error="replace"))
    return out


@pytest.mark.parametrize("name", MODELS)
def test_concurrent_calls_match_serial(name):
    expected = run_all(name)
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: run_all(name), range(32)))
    assert all(r == expected for r in results)

@pytest.mark.skipif(
    not sysconfig.get_config_var("Py_GIL_DISABLED"), reason="needs free-threaded CPython"
)
def test_import_keeps_gil_disabled():
    # conftest imported fasttext; an extension not marked free-threading safe
    # would have re-enabled the GIL on import.
    assert not sys._is_gil_enabled()  # pylint: disable=protected-access
