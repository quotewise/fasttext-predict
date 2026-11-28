import json
import os

import pytest

import fasttext

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")

with open(os.path.join(FIXTURES, "golden.json"), encoding="utf-8") as _f:
    GOLDEN = json.load(_f)

MODELS = sorted(GOLDEN["models"])
SUPERVISED = [name for name in MODELS if "predict" in GOLDEN["models"][name]]
UNSUPERVISED = [name for name in MODELS if name not in SUPERVISED]

# Vectors are float32 sums; compilers may contract to FMA differently than the
# official build, so compare with a float32-scale tolerance.
VEC_TOL = {"rel": 1e-5, "abs": 1e-6}


def fixture_path(name):
    return os.path.join(FIXTURES, name)


_cache = {}


def load(name):
    if name not in _cache:
        _cache[name] = fasttext.load_model(fixture_path(name))
    return _cache[name]


@pytest.fixture(params=MODELS)
def any_model(request):
    return request.param, load(request.param), GOLDEN["models"][request.param]


@pytest.fixture(params=SUPERVISED)
def sup_model(request):
    return request.param, load(request.param), GOLDEN["models"][request.param]


@pytest.fixture(params=UNSUPERVISED)
def unsup_model(request):
    return request.param, load(request.param), GOLDEN["models"][request.param]
