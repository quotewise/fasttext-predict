"""A truncated or corrupted model file must raise ValueError: never hang, crash or load garbage."""

import struct

import pytest

import fasttext
from conftest import fixture_path

# File layout offsets (format version 12).
ARGS = 8  # after magic + version
DIM, BUCKET, MINN, MAXN = ARGS, ARGS + 32, ARGS + 36, ARGS + 40
LOSS, MODEL = ARGS + 24, ARGS + 28
DICT = ARGS + 12 * 4 + 8  # 12 int32 args + double t
SIZE, NWORDS, NLABELS, PRUNEIDX_SIZE = DICT, DICT + 4, DICT + 8, DICT + 20


def read(name):
    with open(fixture_path(name), "rb") as f:
        return f.read()


def dict_end(data):
    """Offset just past the dictionary (and prune index), plus the word entry offsets."""
    size, _, _ = struct.unpack_from("<iii", data, SIZE)
    (pruneidx_size,) = struct.unpack_from("<q", data, PRUNEIDX_SIZE)
    pos, entries = DICT + 28, []
    for _ in range(size):
        end = data.index(b"\0", pos)
        entries.append(end + 1)  # offset of this entry's int64 count
        pos = end + 1 + 8 + 1
    return pos + 8 * max(pruneidx_size, 0), entries


def dense_offsets(data):
    """(input matrix header, output matrix header) for a non-quantized model."""
    pos, _ = dict_end(data)
    inp = pos + 1  # quant_input flag
    m, n = struct.unpack_from("<qq", data, inp)
    out = inp + 16 + m * n * 4 + 1  # qout flag
    return inp, out


def patch(data, offset, fmt, value):
    out = bytearray(data)
    struct.pack_into(fmt, out, offset, value)
    return bytes(out)


def load_bytes(tmp_path, data, name="m.bin"):
    path = tmp_path / name
    path.write_bytes(data)
    return fasttext.load_model(str(path))


@pytest.mark.parametrize("name", ["sup_softmax.bin", "sup_quant.ftz", "unsup_cbow.bin"])
def test_fixtures_load(name):
    fasttext.load_model(fixture_path(name))


def test_missing_file():
    with pytest.raises(ValueError, match="cannot be opened"):
        fasttext.load_model("/nonexistent/model.bin")


def test_directory(tmp_path):
    with pytest.raises(ValueError):
        fasttext.load_model(str(tmp_path))


@pytest.mark.parametrize("data", [b"", b"\0" * 4, b"not a model at all"])
def test_garbage(tmp_path, data):
    with pytest.raises(ValueError):
        load_bytes(tmp_path, data)


def test_wrong_version(tmp_path):
    with pytest.raises(ValueError, match="wrong file format"):
        load_bytes(tmp_path, patch(read("sup_hs.bin"), 4, "<i", 13))


@pytest.mark.parametrize("name", ["sup_hs.bin", "sup_badutf8.bin", "sup_quant.ftz"])
def test_every_truncation_raises(tmp_path, name):
    data = read(name)
    path = tmp_path / name
    for length in range(len(data)):
        path.write_bytes(data[:length])
        with pytest.raises(ValueError):
            fasttext.load_model(str(path))


CORRUPTIONS = {
    "dim zero": (DIM, "<i", 0),
    "dim negative": (DIM, "<i", -8),
    "dim larger than matrix": (DIM, "<i", 1000),
    "dim smaller than matrix": (DIM, "<i", 4),
    "bucket larger than matrix": (BUCKET, "<i", 10**7),
    "bucket negative": (BUCKET, "<i", -1),
    "minn negative": (MINN, "<i", -1),
    "maxn negative": (MAXN, "<i", -2**31),
    "loss out of range": (LOSS, "<i", 9),
    "model out of range": (MODEL, "<i", 0),
    "size negative": (SIZE, "<i", -1),
    "size huge": (SIZE, "<i", 2**31 - 1),
    "nwords mismatch": (NWORDS, "<i", 0),
    "nwords negative": (NWORDS, "<i", -5),
    "nlabels mismatch": (NLABELS, "<i", 3),
    "pruneidx_size huge": (PRUNEIDX_SIZE, "<q", 2**40),
    "pruneidx_size negative": (PRUNEIDX_SIZE, "<q", -7),
}


@pytest.mark.parametrize("case", sorted(CORRUPTIONS))
def test_corrupt_header(tmp_path, case):
    offset, fmt, value = CORRUPTIONS[case]
    with pytest.raises(ValueError):
        load_bytes(tmp_path, patch(read("sup_softmax.bin"), offset, fmt, value))


def test_bucket_zero_with_subwords(tmp_path):
    # bucket is a divisor for subword/word-ngram hashes; 0 would crash with SIGFPE.
    data = patch(read("sup_softmax.bin"), BUCKET, "<i", 0)
    with pytest.raises(ValueError):
        load_bytes(tmp_path, data)


def test_negative_maxn_without_buckets(tmp_path):
    # Found by fuzzing: maxn < 0 wrapped to a huge size_t, generating n-grams
    # that indexed past an input matrix with no bucket rows (segfault).
    data = patch(read("sup_hs.bin"), MAXN, "<i", -301989888)
    with pytest.raises(ValueError):
        load_bytes(tmp_path, data)


@pytest.mark.parametrize("field, value", [("m", 10**6), ("m", -1), ("n", 4), ("n", 2**62)])
@pytest.mark.parametrize("which", ["input", "output"])
def test_corrupt_matrix_shape(tmp_path, which, field, value):
    data = read("sup_softmax.bin")
    inp, out = dense_offsets(data)
    offset = (inp if which == "input" else out) + (0 if field == "m" else 8)
    with pytest.raises(ValueError):
        load_bytes(tmp_path, patch(data, offset, "<q", value))


@pytest.mark.parametrize("count", [-1, 10**15, 2**63 - 1])
def test_corrupt_count(tmp_path, count):
    # Hierarchical softmax builds a Huffman tree from the counts; absurd ones
    # can make it cyclic (infinite recursion at predict time).
    data = read("sup_hs.bin")
    _, entries = dict_end(data)
    with pytest.raises(ValueError):
        load_bytes(tmp_path, patch(data, entries[-1], "<q", count))


@pytest.mark.parametrize("value", [2, -1])
def test_corrupt_entry_type(tmp_path, value):
    data = read("sup_hs.bin")
    _, entries = dict_end(data)
    with pytest.raises(ValueError):
        load_bytes(tmp_path, patch(data, entries[0] + 8, "<b", value))


def test_label_in_word_region(tmp_path):
    # getLabel() indexes words_[nwords + id]; types must match their region.
    data = read("sup_hs.bin")
    _, entries = dict_end(data)
    with pytest.raises(ValueError):
        load_bytes(tmp_path, patch(data, entries[0] + 8, "<b", 1))


def test_quantized_codesize(tmp_path):
    data = read("sup_quant.ftz")
    pos, _ = dict_end(data)
    codesize_at = pos + 1 + 1 + 16  # quant flag, qnorm flag, m, n
    with pytest.raises(ValueError):
        load_bytes(tmp_path, patch(data, codesize_at, "<i", 7))


def test_huge_k_is_clamped():
    model = fasttext.load_model(fixture_path("sup_softmax.bin"))
    labels, _ = model.predict("goal", k=2**31 - 1)
    assert len(labels) == len(model.get_labels())
