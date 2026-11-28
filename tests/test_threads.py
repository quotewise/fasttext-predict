from concurrent.futures import ThreadPoolExecutor

import pytest

from conftest import MODELS, SUPERVISED, load

TEXTS = [
    f"{a} {b} {c}"
    for a in ("goal", "bread", "code", "guitar", "unknown")
    for b in ("match", "cheese", "kernel", "song", "café")
    for c in ("team", "soup", "bug", "drum", "寿司")
]


def run_all(name):
    model = load(name)
    out = [model.get_sentence_vector(t) for t in TEXTS]
    out += [model.get_word_vector(t.split()[0]) for t in TEXTS]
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
