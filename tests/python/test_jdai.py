# Copyright (c) 2026 Qianqian Fang. All rights reserved.
# Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

"""Tests of the jdai Python module: round trips through every format, numpy element types and
memory orders, zero-copy loading, files and file objects, errors, and the jsonlab-written corpus.

    PYTHONPATH=build-py/bindings/python python3 -m pytest tests/python
"""

import copy
import decimal
import io
import math
import os
import pathlib

import numpy as np
import pytest

import jdai

HERE = pathlib.Path(__file__).resolve().parent
CORPUS = HERE.parent / "reference" / "led-bjdata" / "bjdata"
FORMATS = ["bjdata", "json", "ubjson", "msgpack"]


def same(a, b, path="obj"):
    """Equality of value and type: numpy arrays by dtype, shape and contents (NaN equal to NaN)"""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        assert isinstance(a, np.ndarray) and isinstance(
            b, np.ndarray
        ), f"{path}: {type(a)} vs {type(b)}"
        assert a.dtype == b.dtype, f"{path}: dtype {a.dtype} vs {b.dtype}"
        assert a.shape == b.shape, f"{path}: shape {a.shape} vs {b.shape}"
        equal_nan = a.dtype.kind in "fc"
        assert np.array_equal(a, b, equal_nan=equal_nan), f"{path}: values differ"
        return
    if isinstance(a, dict):
        assert isinstance(b, dict) and list(a) == list(
            b
        ), f"{path}: keys {list(a)} vs {list(b) if isinstance(b, dict) else b}"
        for k in a:
            same(a[k], b[k], f"{path}[{k!r}]")
        return
    if isinstance(a, (list, tuple)):
        assert isinstance(b, list) and len(a) == len(b), f"{path}: {a!r} vs {b!r}"
        for k, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}[{k}]")
        return
    if isinstance(a, float) and math.isnan(a):
        assert isinstance(b, float) and math.isnan(b), f"{path}: {a!r} vs {b!r}"
        return
    assert (
        type(a) is type(b) and a == b
    ), f"{path}: {a!r} ({type(a).__name__}) vs {b!r} ({type(b).__name__})"


# ----------------------------------------------------------------------
# plain values: every format keeps them as they are
# ----------------------------------------------------------------------

PLAIN = {
    "none": None,
    "bools": [True, False],
    "ints": [
        0,
        1,
        -1,
        127,
        128,
        255,
        256,
        -128,
        -129,
        65535,
        65536,
        2**31 - 1,
        -(2**31),
        2**31,
        2**53 + 1,
        -(2**63),
    ],
    "floats": [0.5, -1.25, 1e300, math.pi, 1e-310, -0.0],
    "text": ["", "hello", "héllo wörld", "中文", 'a"b\\c\n\t\u0001', "\U0001f600"],
    "nested": {"a": [1, [2, [3, {"b": None}]]], "c": {}, "d": []},
    "keys": {"": 1, "with space": 2, "é": 3},
}


@pytest.mark.parametrize("fmt", FORMATS)
def test_plain_round_trip(fmt):
    back = jdai.loads(jdai.dumps(PLAIN, format=fmt), format=fmt)
    same(PLAIN, back)


@pytest.mark.parametrize("fmt", ["bjdata", "json", "ubjson"])
def test_big_numbers(fmt):
    v = [2**64 - 1, 2**64, -(2**63) - 1, 10**40, -(10**40)]
    same(v, jdai.loads(jdai.dumps(v, format=fmt), format=fmt))


def test_decimal_and_bignum_text():
    v = decimal.Decimal("3.14159265358979323846264338327950288")
    back = jdai.loads(jdai.dumps([v]))
    assert back == [v] and isinstance(back[0], decimal.Decimal)


def test_json_text_reads_like_the_json_module():
    import json

    text = (
        '{"a": [1, 2.5, -3, 1e2, 12345678901234567890123], "b": true, "c": null, "d": "x\\u00e9"}'
    )
    same(json.loads(text), jdai.loads(text))


def test_surrogate_escapes_keep_invalid_utf8():
    raw = b'"a\xffb"'
    s = jdai.loads(raw, format="json")
    assert s == "a\udcffb"
    assert jdai.dumps(s, format="json").encode("utf-8", "surrogateescape") == raw


def test_unpaired_surrogate_escapes_read_as_replacement_characters():
    for fmt in ("json", "yaml"):
        assert jdai.loads(b'["\\ud800", "\\udc00x", "\\ud800\\u0041"]', format=fmt) == [
            "\ufffd",
            "\ufffdx",
            "\ufffdA",
        ]
        assert jdai.loads(b'["\\ud83d\\ude00"]', format=fmt) == ["\U0001f600"]


def test_tuples_are_lists_and_keys_like_json():
    assert jdai.loads(jdai.dumps((1, 2))) == [1, 2]
    assert jdai.loads(jdai.dumps({1: "a", 2.5: "b", False: "c", None: "d"})) == {
        "1": "a",
        "2.5": "b",
        "false": "c",
        "null": "d",
    }


# ----------------------------------------------------------------------
# numpy arrays
# ----------------------------------------------------------------------

DTYPES = [
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "int64",
    "uint64",
    "float16",
    "float32",
    "float64",
    "bool",
    "complex64",
    "complex128",
]


def sample(dtype, shape):
    n = int(np.prod(shape))
    if dtype == "bool":
        return (np.arange(n) % 3 == 0).reshape(shape)
    a = (np.arange(n) * 7 % 23).astype(dtype).reshape(shape)
    if np.dtype(dtype).kind == "c":
        a = a + 1j * a[::-1].reshape(shape)
    return a.astype(dtype)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(5,), (2, 3), (2, 3, 4), (1, 1, 2, 1), (0,), (3, 0)])
def test_array_round_trip(fmt, dtype, shape):
    a = sample(dtype, shape)
    back = jdai.loads(jdai.dumps({"a": a}, format=fmt), format=fmt)["a"]
    same(a, back)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("compression", ["zlib", "gzip", "zstd", "lz4", "lz4hc", "lzma", "lzip"])
def test_compressed_round_trip(fmt, compression):
    v = {
        "d": np.random.default_rng(1).standard_normal((40, 30)),
        "i": np.arange(1000, dtype=np.int32).reshape(10, 100),
        "c": (np.arange(500) + 2j).reshape(5, 100),
    }
    text = jdai.dumps(v, format=fmt, compression=compression, compress_min=0)
    same(v, jdai.loads(text, format=fmt))


def test_shuffle_and_chunks():
    a = np.random.default_rng(2).standard_normal((64, 64))
    for kw in ({"shuffle": 1}, {"shuffle": 8}, {"chunks": [1000]}, {"shuffle": 8, "chunks": [16]}):
        for fmt in FORMATS:
            same(
                a,
                jdai.loads(
                    jdai.dumps(a, format=fmt, compression="zstd", compress_min=0, **kw), format=fmt
                ),
            )
    for fmt in FORMATS:  # N-D tiles (JData chunk extension)
        same(
            a,
            jdai.loads(
                jdai.dumps(a, format=fmt, compression="zstd", compress_min=0, chunks=[16, 64]),
                format=fmt,
            ),
        )
    with pytest.raises(jdai.JdaiError):
        jdai.dumps(a, compression="zstd", chunks=[16, 64, 2, 2])  # more dimensions than the array


def test_shuffled_blocks(tmp_path):
    # large shuffled arrays are stored in blocks; chunks=False: one payload
    a = np.cumsum(np.random.default_rng(4).standard_normal((1024, 300)), axis=0)
    for x in (a, np.asfortranarray(a), a.ravel(), a + 1j * a[::-1], a.astype(np.float32)):
        kw = {"compression": "zstd", "shuffle": True}
        assert "_ArrayChunks_" in jdai.encode({"a": x}, **kw)["a"]
        assert "_ArrayChunks_" not in jdai.encode({"a": x}, chunks=False, **kw)["a"]
        for ch in (None, False):
            f = str(tmp_path / "b.pmat")
            jdai.save({"a": x, "n": 1}, f, chunks=ch, **kw)
            same(x, jdai.load(f)["a"])
            same(x, jdai.load(f, keys=["a"])["a"])
            jdai.update(f, "a", x * 2, **kw)
            same(x * 2, jdai.load(f)["a"])
            assert jdai.load(f)["n"] == 1
    f = str(tmp_path / "r.pmat")
    jdai.save({"a": a}, f, compression="zstd", shuffle=True)
    same(a[100:120, 5:9], jdai.load_region(f, "a", (slice(100, 120), slice(5, 9))))
    with pytest.raises(ValueError):
        jdai.dumps(a, compression="zstd", chunks=True)


def test_shuffle_true_is_by_element_size():
    # shuffle=True shuffles by the element size (as -1), not by 1 byte (a no-op); False: none
    a = np.cumsum(np.random.default_rng(3).standard_normal(1 << 16))
    size = {
        repr(s): len(jdai.dumps(a, compression="zlib", shuffle=s)) for s in (True, -1, 8, False, 0)
    }
    assert size["True"] == size["-1"] == size["8"]
    assert size["False"] == size["0"] > size["True"]
    ann = jdai.encode({"a": a}, compression="zlib", shuffle=True)["a"]
    assert ann["_ArrayShuffle_"] == 8
    same(a, jdai.decode(ann))


def test_orders_and_layouts():
    a = np.arange(24.0).reshape(2, 3, 4)
    f = np.asfortranarray(a)
    for x in (f, a[:, ::2, :], a.T, a[::-1]):
        same(np.ascontiguousarray(x), np.ascontiguousarray(jdai.loads(jdai.dumps(x))))
    back = jdai.loads(jdai.dumps(f))
    assert (
        back.flags["F_CONTIGUOUS"] and not back.flags["C_CONTIGUOUS"]
    )  # the column-major bytes, kept
    assert jdai.loads(jdai.dumps(f), order="C").flags["C_CONTIGUOUS"]
    assert jdai.loads(jdai.dumps(a), order="F").flags["F_CONTIGUOUS"]
    same(a, jdai.loads(jdai.dumps(f), order="C"))


def test_byte_order():
    a = np.arange(6, dtype=">i4").reshape(2, 3)
    back = jdai.loads(jdai.dumps(a))
    assert back.dtype == np.dtype("int32") and np.array_equal(back, a)


def test_zero_copy_load():
    a = np.arange(10**6, dtype=np.float64)
    back = jdai.loads(jdai.dumps(a))
    assert back.flags["WRITEABLE"] and back.base is not None  # a view of jdai's buffer
    back[0] = 5  # and it can be written
    assert back[0] == 5


def test_numpy_scalars_and_0d():
    v = [
        np.int16(-3),
        np.uint64(2**64 - 1),
        np.float32(1.5),
        np.bool_(True),
        np.array(2.5),
        np.complex128(1 + 2j),
    ]
    back = jdai.loads(jdai.dumps(v))
    assert back[:5] == [-3, 2**64 - 1, 1.5, True, 2.5]
    same(np.array([1 + 2j]), back[5])


def test_string_and_object_arrays_are_lists():
    assert jdai.loads(jdai.dumps(np.array(["ab", "c"]))) == ["ab", "c"]
    assert jdai.loads(jdai.dumps(np.array([1, "x", None], dtype=object))) == [1, "x", None]


def test_bytes_and_extensions():
    v = {"b": b"\x00\x01\xff", "e": jdai.Extension(7, b"payload"), "ba": bytearray(b"xy")}
    back = jdai.loads(jdai.dumps(v))
    assert back["b"] == b"\x00\x01\xff" and back["ba"] == b"xy"
    assert back["e"] == jdai.Extension(7, b"payload") and back["e"].type == 7
    # JSON has no bytes: annotated as _ArrayType_ "byte", they come back as bytes
    assert jdai.loads(jdai.dumps({"b": b"\x00\x01\xff"}, format="json"))["b"] == b"\x00\x01\xff"


def test_nonfinite():
    a = np.array([np.nan, np.inf, -np.inf, 1.0])
    for fmt in FORMATS:
        same(a, jdai.loads(jdai.dumps(a, format=fmt), format=fmt))
    assert jdai.dumps([float("nan")], format="json", encode=False, nonfinite="null") == "[null]"
    assert jdai.loads(jdai.dumps([float("inf")], format="json")) == [float("inf")]
    # an explicit nonfinite applies with encode=True (the default) too
    x = {"x": float("nan"), "l": [float("inf"), -float("inf")]}
    assert jdai.dumps(x, format="json") == '{"x":"_NaN_","l":["_Inf_","-_Inf_"]}'
    assert jdai.dumps(x, format="json", nonfinite="null") == '{"x":null,"l":[null,null]}'
    assert jdai.dumps(x, format="json", nonfinite="literal") == '{"x":NaN,"l":[Infinity,-Infinity]}'


# ----------------------------------------------------------------------
# encode / decode, options
# ----------------------------------------------------------------------


def test_encode_decode():
    v = {"a": np.arange(6, dtype=np.int16).reshape(2, 3), "c": np.array([1 + 2j, 3j]), "n": [1, 2]}
    e = jdai.encode(v, annotate=True)
    assert e["a"]["_ArrayType_"] == "int16" and list(e["a"]["_ArraySize_"]) == [2, 3]
    assert e["c"]["_ArrayIsComplex_"] is True
    same(v, jdai.decode(e))
    z = jdai.encode(v, compression="zlib", compress_min=0, base64=True)
    assert isinstance(z["a"]["_ArrayZipData_"], str)
    same(v, jdai.decode(z))


def test_decode_jsonlab_style_annotations():
    ann = {"_ArrayType_": "double", "_ArraySize_": [2, 3], "_ArrayData_": [1, 2, 3, 4, 5, 6]}
    same(np.arange(1.0, 7.0).reshape(2, 3), jdai.decode(ann))
    col = dict(ann, _ArrayOrder_="c")
    same(np.arange(1.0, 7.0).reshape(3, 2).T, np.ascontiguousarray(jdai.decode(col)))


def test_json_options():
    v = {"a": [1, 2], "b": {"c": 0.1}}
    assert jdai.dumps(v, format="json") == '{"a":[1,2],"b":{"c":0.1}}'
    pretty = jdai.dumps(v, format="json", indent=2)
    assert "\n  " in pretty and jdai.loads(pretty) == v
    assert jdai.dumps([1 / 3], format="json", float_digits=4) == "[0.3333]"


def test_soa():
    recs = [{"id": 1, "v": 1.5}, {"id": 2, "v": 2.5}, {"id": 3, "v": 3.5}]
    for soa in ("col", "row"):
        b = jdai.dumps(recs, soa=soa)
        assert b.startswith(b"[$") or b.startswith(b"{$")
        assert jdai.loads(b) == recs
    cols = jdai.loads(jdai.dumps(recs), soa="columns")
    same(np.array([1.5, 2.5, 3.5]), cols["v"])
    assert jdai.dumps(recs, soa=None).startswith(b"[{")


def test_soa_integer_columns():
    # a Python int takes the smallest integer type that holds it, so a column of ints mixes types:
    # the column takes one type that holds them all (it used to rule the structure of arrays out)
    recs = [{"id": i, "d": i - 500, "big": i * 10000000, "x": i * 0.5} for i in range(1000)]
    for soa in ("col", "row"):
        b = jdai.dumps(recs, soa=soa)
        assert b.startswith(b"[$") or b.startswith(b"{$")
        assert jdai.loads(b) == recs
    cols = jdai.loads(jdai.dumps(recs), soa="columns")
    assert (
        cols["id"].dtype == np.int16
        and cols["d"].dtype == np.int16
        and cols["big"].dtype == np.int64
    )
    same((np.arange(1000) - 500).astype(np.int16), cols["d"])
    # values no one integer type holds, or ints beside floats: still a list of objects
    assert jdai.dumps([{"a": -1}, {"a": 2**63}]).startswith(b"[{")
    assert jdai.dumps([{"a": 1}, {"a": 2.5}]).startswith(b"[{")


def test_ubjson_is_big_endian():
    assert jdai.dumps(1000, format="ubjson") == b"I\x03\xe8"
    assert jdai.dumps(1000, format="bjdata") == b"I\xe8\x03"
    assert jdai.dumps(40000, format="bjdata") == b"u\x40\x9c"
    assert jdai.dumps(np.uint16(1000), format="bjdata") == b"u\xe8\x03"  # numpy keeps its type


def test_nd_arrays_are_native_in_bjdata():
    a = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
    assert jdai.dumps(a) == b"[$U#[$U#U\x03\x02\x03\x04" + a.tobytes()  # row-major dims
    f = np.asfortranarray(a)
    assert jdai.dumps(f) == b"[$U#[[$U#U\x03\x02\x03\x04]" + f.tobytes(order="F")  # column-major
    same(a, np.ascontiguousarray(jdai.loads(jdai.dumps(f))))


# ----------------------------------------------------------------------
# files
# ----------------------------------------------------------------------


def test_files_by_name_and_format(tmp_path):
    v = {"a": np.arange(12.0).reshape(3, 4), "s": "x"}
    for name, magic in (
        ("x.bjd", b"{"),
        ("x.json", b"{"),
        ("x.jnii", b'{"'),
        ("x.ubj", b"{"),
        ("x.msgpack", b"\x82"),
    ):
        p = tmp_path / name
        jdai.save(v, p)
        assert p.read_bytes().startswith(magic)
        same(v, jdai.load(p))
        same(v, jdai.load(str(p)))


def test_file_objects(tmp_path):
    v = {"a": np.arange(5, dtype=np.uint16), "t": "é"}
    buf = io.BytesIO()
    jdai.save(v, buf)
    same(v, jdai.load(io.BytesIO(buf.getvalue())))
    p = tmp_path / "t.json"
    with open(p, "w", encoding="utf-8") as f:
        jdai.save(v, f)
    with open(p, encoding="utf-8") as f:
        same(v, jdai.load(f))


# ----------------------------------------------------------------------
# errors
# ----------------------------------------------------------------------


def test_errors():
    with pytest.raises(jdai.JdaiError):
        jdai.loads(b"[$U#U\x05\x01\x02")  # truncated
    with pytest.raises(ValueError):  # JdaiError is a ValueError
        jdai.loads('{"a": }')
    with pytest.raises(TypeError):
        jdai.dumps({"f": object()})
    with pytest.raises(TypeError):
        jdai.dumps({(1, 2): 3})
    loop = []
    loop.append(loop)
    with pytest.raises(ValueError):
        jdai.dumps(loop)
    with pytest.raises(ValueError):
        jdai.dumps(1, format="toml")
    with pytest.raises(ValueError):
        jdai.dumps(np.arange(400), compression="nope")
    with pytest.raises(FileNotFoundError if False else Exception):
        jdai.load("/nonexistent/file.bjd")


def test_threads():
    n = jdai.threads()
    jdai.set_threads(2)
    assert jdai.threads() == 2
    a = np.random.default_rng(3).standard_normal(10**6)
    same(a, jdai.loads(jdai.dumps(a, compression="zlib")))
    jdai.set_threads(n)


# ----------------------------------------------------------------------
# the corpus: mima's .bjd files and led's reading of them (.json, from bjd2json); each .bjd reads
# as its .json twin does, except where led's reader is known to differ
# ----------------------------------------------------------------------

LED_DIFFERS = {
    "soa_nd": "led flattens an N-D structure-of-arrays into one list of records",
    "soa_nested": "led reads a nested record's columns interleaved (the spec is ambiguous; see the jdai notes)",
}
CASES = sorted(p.stem for p in CORPUS.glob("*.json")) if CORPUS.is_dir() else []


@pytest.mark.skipif(not CASES, reason="reference corpus not found")
@pytest.mark.parametrize("name", CASES)
def test_corpus_bjd_matches_json(name):
    if name in LED_DIFFERS:
        pytest.skip(LED_DIFFERS[name])
    b = jdai.load(CORPUS / (name + ".bjd"))
    j = jdai.load(CORPUS / (name + ".json"))
    assert loose(b, j), f"{name}: {b!r} vs {j!r}"
    # and survive a round trip through every format
    for fmt in FORMATS:
        same(b, jdai.loads(jdai.dumps(b, format=fmt), format=fmt))


def loose(a, b):
    """Equal in value: numbers whatever their type, arrays against nested lists"""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        x, y = np.asarray(a), np.asarray(b)
        if x.dtype == object or y.dtype == object:
            return False
        return x.shape == y.shape and np.allclose(
            x.astype(complex), y.astype(complex), equal_nan=True, rtol=1e-6
        )
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a) == list(b) and all(loose(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(loose(x, y) for x, y in zip(a, b))
    if (
        isinstance(a, (int, float))
        and isinstance(b, (int, float))
        and not isinstance(a, bool)
        and not isinstance(b, bool)
    ):
        return a == b or (a != a and b != b) or math.isclose(a, b, rel_tol=1e-6)
    return a == b


# ----------------------------------------------------------------------
# JSON-Mmap: tables in .pmat/.jmat files, reading members through them, updates in place
# ----------------------------------------------------------------------

MMAP_DOC = {"name": "scan", "image": np.arange(4096.0).reshape(64, 64), "n": 7, "a.b": [1, 2, 3]}


@pytest.mark.parametrize("ext", ["pmat", "jmat"])
def test_mmap_table_by_default(tmp_path, ext):
    p = tmp_path / ("x." + ext)
    jdai.save(MMAP_DOC, p)
    t = jdai.mmap(p)
    names = [r[0] for r in t]
    assert names[:3] == ["MmapVersion", "ReferenceFileBytes", "$"]
    assert {"$.name", "$.image", "$.n", "$['a.b']"} <= set(names)
    assert dict(t)["ReferenceFileBytes"] == p.stat().st_size
    same(MMAP_DOC, jdai.load(p))  # the document, not [table, document]
    q = tmp_path / ("y." + ("bjd" if ext == "pmat" else "json"))
    jdai.save(MMAP_DOC, q)
    assert jdai.mmap(q) is None  # other names: no table unless asked
    jdai.save(MMAP_DOC, q, mmap=True)
    assert jdai.mmap(q) is not None
    jdai.save(MMAP_DOC, p, mmap=False)
    assert jdai.mmap(p) is None


@pytest.mark.parametrize("ext", ["pmat", "jmat"])
def test_mmap_keys(tmp_path, ext):
    p = tmp_path / ("x." + ext)
    jdai.save(MMAP_DOC, p)
    assert jdai.load(p, keys="n") == 7
    got = jdai.load(p, keys=["name", "a.b"])
    assert got == {"name": "scan", "a.b": [1, 2, 3]}
    same(MMAP_DOC["image"], jdai.load(p, keys="image"))
    assert jdai.load(p, keys="$['a.b'][1]") == 2  # a path (from a full parse: not in the table)
    with pytest.raises(KeyError):
        jdai.load(p, keys="missing")
    plain = tmp_path / "plain.json"  # without a table: the same answers
    jdai.save(MMAP_DOC, plain)
    assert jdai.load(plain, keys=["n", "name"]) == {"n": 7, "name": "scan"}


@pytest.mark.parametrize("ext", ["pmat", "jmat"])
def test_mmap_update(tmp_path, ext):
    p = tmp_path / ("x." + ext)
    jdai.save(MMAP_DOC, p)
    size = p.stat().st_size
    jdai.update(p, "name", "ok")  # fits: in place
    assert p.stat().st_size == size and jdai.load(p, keys="name") == "ok"
    big = np.ones((100, 100))
    jdai.update(p, "n", big)  # too large: appended, referred to
    assert p.stat().st_size > size
    same(big, jdai.load(p, keys="n"))
    back = jdai.load(p)
    same(big, back["n"])
    assert back["name"] == "ok" and back["a.b"] == [1, 2, 3]
    assert dict(jdai.mmap(p))["ReferenceFileBytes"] == p.stat().st_size
    jdai.update(p, "name", "x" * 1000)  # a longer string: moved after the document
    assert jdai.load(p, keys="name") == "x" * 1000
    jdai.update(p, "added", [1, 2])  # not in the table: the file is written again
    back = jdai.load(p)
    assert back["added"] == [1, 2] and back["name"] == "x" * 1000
    same(big, back["n"])
    assert (
        jdai.load(p, keys="added") == [1, 2]
        and dict(jdai.mmap(p))["ReferenceFileBytes"] == p.stat().st_size
    )
    q = tmp_path / "plain.bjd"
    jdai.save(MMAP_DOC, q)
    with pytest.raises(jdai.JdaiError):
        jdai.update(q, "n", 1)


def test_mmap_scan_and_bytes(tmp_path):
    p = tmp_path / "doc.json"
    p.write_text('{"a": [1, {"b": 2}], "c": "x"}')
    t = jdai.mmap(p, scan=True)
    assert ["$.a[1].b", [17, 1, 1]] in t
    b = jdai.dumps({"a": 1, "b": "two"}, mmap=True)
    assert b.startswith(b"[[") and jdai.loads(b) == {"a": 1, "b": "two"}
    assert jdai.loads(b, keys="b") == "two"
    s = jdai.dumps({"a": 1}, format="json", mmap=True)
    assert s.startswith("[\n") and jdai.loads(s) == {"a": 1}


# ----------------------------------------------------------------------
# enumerations (JData _EnumKey_ / _EnumValue_) for lists of repeated strings
# ----------------------------------------------------------------------


def test_enum_round_trip(tmp_path):
    words = ["alpha", "beta", "gamma", None]
    col = [words[(k * 7) % 4] for k in range(10**5)]
    for fmt in FORMATS:
        same(col, jdai.loads(jdai.dumps(col, format=fmt), format=fmt))
    e = jdai.encode(col)
    assert e["_EnumKey_"] == ["alpha", "gamma", "beta"] and e["_EnumValue_"].dtype == np.uint8
    assert jdai.encode(col, enum=False) == col
    plain, coded = jdai.dumps(col, enum=False), jdai.dumps(col)
    assert len(coded) * 5 < len(plain)
    back = jdai.loads(coded)
    # the same few str objects: found by the address of the text in a small table, where two of the
    # words may share a slot by chance (then they are only made again), so one of several loads will do
    hold = []
    for k in range(8):
        hold.append((back, bytearray(5000 * k + 24)))
        if len({id(x) for x in back}) == 4:
            break
        back = jdai.loads(jdai.dumps(col))
        assert back == col
    else:
        raise AssertionError("no load shares its strings")


def test_enum_columns_through_the_table(tmp_path):
    tb = {
        "x": np.arange(1000.0),
        "cat": ["c%d" % (k % 7) for k in range(1000)],
        "free": ["u%d" % k for k in range(1000)],
    }
    p = tmp_path / "t.pmat"
    jdai.save(tb, p, compression="zstd")
    assert jdai.load(p, keys="cat") == tb["cat"]
    same(tb, jdai.load(p))
    assert jdai.load(p, decode=False)["cat"]["_EnumKey_"][:2] == ["c0", "c1"]
    assert isinstance(jdai.load(p, decode=False)["free"], list)  # all distinct: stays a list


def test_builder_strings_not_mixed_up():
    # escaped strings share a scratch buffer, decoded enumerations free their keys: no string may
    # come back as another one that once had the same address
    doc = {"a": ['x\\"%d' % k for k in range(50)], "b": ["y\\n%d" % (k % 3) for k in range(40)]}
    for c in "cdefgh":
        doc[c] = ["%s%d" % (c, k % 4) for k in range(64)]
    for fmt in ("json", "bjdata"):
        same(doc, jdai.loads(jdai.dumps(doc, format=fmt), format=fmt))


def test_builder_placeholders():
    # annotations held back and decoded together: each lands back in its own place
    rng = np.random.default_rng(3)
    a = [rng.random((2, 50)) for _ in range(6)]
    doc = {
        "first": a[0],
        "list": [1, a[1], "x", [a[2], a[3]], {"in": a[4]}],
        "mid": "m",
        "last": a[5],
    }
    for z in ["zlib", "lz4", None]:
        b = jdai.dumps(doc, format="bjdata", compression=z, compress_min=0)
        got = jdai.loads(b, format="bjdata")
        assert list(got) == ["first", "list", "mid", "last"]
        assert np.array_equal(got["first"], a[0]) and np.array_equal(got["last"], a[5])
        lst = got["list"]
        assert lst[0] == 1 and lst[2] == "x" and got["mid"] == "m"
        assert np.array_equal(lst[1], a[1]) and np.array_equal(lst[3][0], a[2])
        assert np.array_equal(lst[3][1], a[3]) and np.array_equal(lst[4]["in"], a[4])
        two = jdai.loads(b + b, format="bjdata")  # two roots: each its own batch
        assert len(two) == 2 and np.array_equal(two[1]["list"][3][1], a[3])


@pytest.mark.parametrize("ext", ["pmat", "jmat"])
def test_mmap_root_list_paths(tmp_path, ext):
    # a root list: each item located ($[k]), not its members as members of the root
    doc = [
        {"id": k, "name": "item%d" % k, "tags": ["a", "b"], "sub": {"x": k * 2, "s": "text" * 3}}
        for k in range(50)
    ]
    p = str(tmp_path / ("doc." + ext))
    jdai.save(doc, p)
    paths = [r[0] for r in jdai.mmap(p) if r[0].startswith("$")]
    assert paths[0] == "$" and paths[1:] == ["$[%d]" % k for k in range(50)]
    assert jdai.load(p) == doc
    assert jdai.load(p, keys="$[7]") == doc[7]
    assert jdai.load(p, keys="$[7].sub.x") == 14  # inside a located item
    ref = copy.deepcopy(doc)
    jdai.update(p, "$[3]", {"id": -1})  # in place (smaller)
    ref[3] = {"id": -1}
    assert jdai.load(p) == ref and jdai.load(p, keys="$[3]") == ref[3]
    jdai.update(p, "$[5].sub.s", "t")  # in place of the located $[5]
    ref[5]["sub"]["s"] = "t"
    assert jdai.load(p) == ref and jdai.load(p, keys="$[5].sub") == ref[5]["sub"]
    jdai.update(p, "$[6].name", "n" * 1000)  # does not fit: the file again
    ref[6]["name"] = "n" * 1000
    got = jdai.load(p)
    assert got == ref and type(got[9]["id"]) is int  # integers stay integers
    with pytest.raises(Exception):
        jdai.update(p, "$[99].id", 1)


def test_update_json_rewrite_keeps_integers(tmp_path):
    p = str(tmp_path / "w.jmat")
    jdai.save({"a": 1, "b": [1, 2, 3], "c": {"d": 4}}, p)
    jdai.update(p, "a", "x" * 100)  # does not fit: moved or rewritten
    jdai.update(p, "$.c.e", 5)  # a new member: rewritten
    got = jdai.load(p)
    assert got == {"a": "x" * 100, "b": [1, 2, 3], "c": {"d": 4, "e": 5}}
    assert all(type(x) is int for x in got["b"]) and type(got["c"]["d"]) is int


def test_load_view(tmp_path):
    # view=True: uncompressed arrays are views of the mapped file, never written back to it
    a = np.arange(60.0).reshape(3, 4, 5)
    p = str(tmp_path / "v.pmat")
    jdai.save({"a": a, "z": np.ones(1000), "s": "text"}, p, compression="zlib")
    v = jdai.load(p, view=True)
    assert np.array_equal(v["a"], a) and v["s"] == "text" and np.array_equal(v["z"], np.ones(1000))
    assert not v["a"].flags.owndata
    one = jdai.load(p, keys="a", view=True)
    one[0, 0, 0] = -1
    assert jdai.load(p, keys="a")[0, 0, 0] == 0  # the file is not changed
    del v, one


DIRECT_CASES = [
    {
        "a": np.arange(12.0).reshape(3, 4),
        "big": np.linspace(0, 1, 5000),
        "c": np.ones(5) + 1j,
        "s": "x",
        "n": None,
        "t": True,
        "ints": [
            0,
            255,
            256,
            32767,
            32768,
            65535,
            65536,
            2**31 - 1,
            2**31,
            2**32 - 1,
            2**32,
            -1,
            -128,
            -129,
            -32768,
            -32769,
            -(2**31),
            -(2**31) - 1,
            2**63 - 1,
            2**64 - 1,
            2**70,
            -(2**63),
        ],
        "floats": [0.5, float("inf"), -0.0],
        "tags": ["a", "b", "a"] * 10,
        "distinct": ["s%d" % i for i in range(40)],
        "half": ["s%d" % (i % 20) for i in range(40)],
        "half1": ["s%d" % (i % 21) for i in range(40)],
        "tags_none": [None, "a", None, "b"] * 8,
        "recs": [{"x": 1, "y": "a"}, {"x": 2, "y": "b"}],
        "recs2": [{"x": 1}, {"y": 2}],
        "grid": [[{"a": 1}, {"a": 2}], [{"a": 3}, {"a": 4}]],
        "tup": (1, 2),
        "by": b"\x00\x01",
        "dec": decimal.Decimal("1.5"),
        "u": "é",
        "e": "",
        1: "intkey",
        "sur": "\udcff",
        "\udcfe": "k",
        "np": np.float32(1.5),
        "arrs": [np.arange(3)] * 3,
        "pay": {"_ArrayType_": "double", "_ArraySize_": [2], "_ArrayData_": [1.0, 2.0]},
    },
    [{"a": 1, "b": [1, 2]}, {"c": "x"}] * 3,
    [1, "a", np.float32(1.5), (1, 2), np.arange(3), [1], {"a": 1}, None, b"xy"],
    [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}],
    3.5,
    ["s%d" % (i % 3) for i in range(40)],
    {
        "k": ["k%d" % (i % 300) for i in range(1000)],
        "n": [None] + ["a", "b"] * 20,
        "sur": ["\udcff", "x"] * 10,
        "deep": {"l": [["a", "b"] * 10, "x"], "m": ["q%d" % (i % 2) for i in range(20)]},
    },
    {
        "cat": ["c%02d" % (i % 20) for i in range(5000)],
        "x": np.arange(5000.0),
        "name": ["n%d" % (i % 2000) for i in range(5000)],
    },
    # lists of records that are, or turn out not to be, structures of arrays
    {
        "late": [{"a": None, "b": 1}] * 5 + [{"a": 2, "b": 3}],
        "none": [{"a": None}] * 6,
        "nulltext": [{"a": "x"}] * 5 + [{"a": None}],
        "mixed": [{"a": 1}] * 5 + [{"a": 1.5}],
        "bools": [{"a": 1}, {"a": True}],
        "signs": [{"a": -1}] * 5 + [{"a": 2**64 - 1}],
        "sub": [{"a": {"b": None, "c": "x"}}] * 5 + [{"a": {"b": 1, "c": "y"}}],
        "suborder": [{"a": {"b": 1, "c": 2}}] * 5 + [{"a": {"c": 1, "b": 2}}],
        "lists": [{"a": 1, "b": [1, 2]}] * 6,
        "enums": [{"a": 1, "b": ["p", "q", None] * 20}] * 6,
        "arrays": [{"a": np.arange(3)}] * 6,
        "empty": [{}, {}],
        "more": [{"a": 1}] * 5 + [{"a": 1, "b": 2}],
    },
    # columns of every kind: integer types at their limits, text forms, nested records
    {
        "ints%d" % k: [{"i": v} for v in vs]
        for k, vs in enumerate(
            [
                [0, 255],
                [0, 256],
                [1, 32768],
                [1, 65536],
                [1, 2**31],
                [1, 2**32],
                [-128, 127],
                [-1, 128],
                [-129, 5],
                [-1, 40000],
                [-(2**31), 2**31 - 1],
                [-1, 2**31],
                [-(2**63), 2**63 - 1],
                [None, 7, None],
                [2**63, 1],
            ]
        )
    },
    {
        "dict": [{"t": "ab"[k % 2]} for k in range(12)],
        "dict300": [{"t": "v%d" % (k % 300)} for k in range(1000)],
        "fixed": [{"t": "é" * k} for k in range(9)],
        "offset": [{"t": "z" * (k * 40), "n": k, "s": {"u": "w" * (300 - k)}} for k in range(9)],
        "blank": [{"t": ""}, {"t": ""}],
        "surrogates": [{"t": "\udcc3\udca9"}, {"t": "é"}, {"t": "é"}, {"t": "é"}],
        "sub": [{"a": {"b": {"c": k, "d": None if k else 1.5}}, "e": k > 2} for k in range(7)],
        "long": [{"i": k, "x": k / 7, "t": "n%d" % k} for k in range(5000)],
    },
    [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}],
    {"n": {1: 2, None: 3, True: 4, 2.5: {7: [1]}}, "l": [{1: 2}, {1: 3}]},
    # text around the sizes of the writer's buffers
    {
        "t": [
            "x" * n for n in (1, 254, 255, 256, 2047, 2048, 16383, 16384, 70000, 1 << 20, 3 << 20)
        ],
        "k" * 300: 1,
    },
    [{"i": k, "l": [k, "é" * (k % 200)]} for k in range(20000)],
]


@pytest.mark.parametrize("case", range(len(DIRECT_CASES)))
@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"mmap": True},
        {"compression": "zstd", "compress_min": 0, "mmap": True},
        {"soa": None},
        {"soa": "row", "mmap": True},
        {"soa_threshold": 0},
        {"soa_threshold": 1, "mmap": True},
        {"enum": False, "mmap": True},
        {"compression": "zlib", "compress_min": 100},
    ],
)
def test_direct_bjdata_same_bytes(case, kw):
    # BJData written straight from Python objects is byte for byte what the jdai-tree path writes
    d = DIRECT_CASES[case]
    try:
        jdai._set_direct(True)
        a = jdai.dumps(d, **kw)
        jdai._set_direct(False)
        b = jdai.dumps(d, **kw)
    finally:
        jdai._set_direct(True)
    assert a == b


def test_member_names_alike():
    # names with the same length and ends, more names than are kept at hand, and odd ones
    d = {"abcdefgh%06dabcdefgh" % k: k for k in range(5000)}
    d.update({"": 1, "a": 2, "a\0": 3, "é": 4, "\udc80": 5, "x" * 500: 6})
    docs = [d, [dict(d), dict(reversed(list(d.items())))]]
    for x in docs:
        y = jdai.loads(jdai.dumps(x, soa=None))
        assert y == x
    assert list(y[1]) == list(docs[1][1])


def test_strings_of_values_at_reused_addresses():
    # texts of a value freed before the next one is converted: never those of the one before
    def enum(*w):
        return {"a": [w[i % len(w)] for i in range(40)]}

    def table(c):
        return [{"i": i, "t": "%s%d" % (c, i)} for i in range(5)]

    roots = [enum("red", "blue"), enum("cat", "dog"), enum("x", "y", "z")]
    for fmt, none in (("bjdata", b""), ("json", ""), ("msgpack", b"")):
        many = none.join(jdai.dumps(r, format=fmt) for r in roots)
        assert jdai.loads(many, format=fmt) == roots
    d = [table("a"), 1, table("b"), table("c"), {"z": table("d")}]
    for decode in (True, False):
        assert jdai.loads(jdai.dumps(d), decode=decode) == d


def test_lists_and_messagepack_straight_to_python():
    msg = {
        "n": [
            0,
            127,
            128,
            255,
            65535,
            2**32,
            2**64 - 1,
            -1,
            -32,
            -33,
            -129,
            -40000,
            -(2**40),
        ],
        "x": [1.5, -0.0, float("inf"), None, True, False],
        "t": ["", "a", "é" * 20, "x" * 31, "x" * 32, "x" * 300, "x" * 70000],
        "l": [
            [],
            [[]],
            [[1, [2, [3]]], 4],
            {},
            [{"a": [1, {"b": []}]}],
            list(range(20)),
            [0] * 70000,
        ],
        "m": {"k%d" % k: k for k in range(70000)},
        "e": ["p", "q"] * 40,
        "a": [np.arange(6.0).reshape(1, 2, 3), 7, [np.arange(3) * 1j, "z"], np.arange(5000)],
    }
    for fmt in ("msgpack", "bjdata", "ubjson"):
        for kw in ({}, {"compression": "zlib", "compress_min": 0}):
            r = jdai.loads(jdai.dumps(msg, format=fmt, **kw), format=fmt)
            assert all(r[k] == msg[k] for k in "nxtlme") and r["a"][1] == 7 and r["a"][2][1] == "z"
            for got, want in (
                (r["a"][0], msg["a"][0]),
                (r["a"][2][0], msg["a"][2][0]),
                (r["a"][3], msg["a"][3]),
            ):
                assert np.array_equal(got, want) and got.shape == want.shape
    # keys that are no text, containers of unknown length, a typed array; roots; nesting; cut data
    assert jdai.loads(
        b"\x83\x01\x02\xc0\x03\xcb\x3f\xf8" + bytes(6) + b"\x04", format="msgpack"
    ) == {"1": 2, "null": 3, "1.5": 4}
    q = b"\xc1\xc3\x01\xc1\x01\xa1k\x02\xc1\x00\xc1\xcc\x01\x00\x00\x00\x02\x05\x06\xc1\xc2"
    r = jdai.loads(q, format="msgpack")
    assert r[:2] == [1, {"k": 2}] and r[2].tolist() == [5, 6]
    assert jdai.loads(b"\x01\x91\x02", format="msgpack") == [1, [2]]
    for bad in [q[:k] for k in range(len(q))] + [
        b"\x91" * 200000 + b"\x01",
        b"\xdd\xff\xff\xff\xff\x01",
        b"\xc1\xc2",
    ]:
        with pytest.raises(jdai.JdaiError):
            jdai.loads(bad, format="msgpack")


def test_root_list_locates_containers_only(tmp_path):
    p = str(tmp_path / "l.pmat")
    jdai.save([1, "a", {"x": 1}, [2, 3], 4.5, np.arange(3)], p)
    assert [r[0] for r in jdai.mmap(p) if r[0].startswith("$")] == ["$", "$[2]", "$[3]", "$[5]"]
    assert jdai.load(p, keys="$[2]") == {"x": 1} and jdai.load(p)[1] == "a"


def test_update_array_in_place(tmp_path):
    p = str(tmp_path / "u.pmat")
    a = np.arange(200000.0).reshape(400, 500)
    jdai.save({"a": a, "b": a + 1, "s": "x"}, p)
    size = os.path.getsize(p)
    jdai.update(p, "a", a * 2)  # the same size: written where it was
    assert os.path.getsize(p) == size
    got = jdai.load(p)
    assert np.array_equal(got["a"], a * 2) and np.array_equal(got["b"], a + 1) and got["s"] == "x"


def test_nd_tiles_and_regions(tmp_path):
    """JData N-D tiles (chunk extension): round trips, special chunks, the index, and jdai.load_region"""
    rng = np.random.default_rng(3)
    arrs = [
        rng.standard_normal((37, 50, 23)).astype(np.float32),
        np.asfortranarray(rng.standard_normal((40, 31, 20))),
        (rng.standard_normal((19, 20, 21)) + 1j * rng.standard_normal((19, 20, 21))).astype(
            np.complex64
        ),
        np.pad(rng.standard_normal((10, 10, 10)).astype(np.float32), 15),
    ]
    regions = [
        (5,),
        (slice(None), 7),
        (slice(None), slice(None), -1),
        (slice(3, 30), slice(10, 12), slice(0, 20)),
        (1, 2, 3),
        (slice(None),),
        (slice(2, None, 3),),
        (slice(5, 5),),
    ]
    f = str(tmp_path / "r.pmat")
    for a in arrs:
        for ch in (
            {"shape": [8, 16, 8], "index": True, "slack": 8, "constants": True},
            [16, 16],
            [500],
            None,
        ):
            for codec in ("zstd", "lz4", "zlib"):
                jdai.save(
                    {"img": a, "x": "hi"},
                    f,
                    compression=codec,
                    shuffle=-1,
                    compress_min=0,
                    chunks=ch,
                )
                same(a, jdai.load(f)["img"])
                for r in regions:
                    got = jdai.load_region(f, "img", r)
                    assert got.shape == a[r].shape and np.array_equal(got, a[r])
    # chunks="auto": N-D tiles for arrays of 2 MiB or more, one payload below; regions and updates work
    big = np.repeat(
        rng.standard_normal((32, 40, 20)).astype(np.float32), 4, axis=0
    )  # 128x40x20 float32
    big = np.ascontiguousarray(np.tile(big, (1, 4, 4)))  # 128x160x80: 6.25 MiB
    for ch in ("auto", {"shape": "auto", "index": True, "slack": 16}):
        jdai.save({"img": big, "small": arrs[0]}, f, compression="zstd", shuffle=-1, chunks=ch)
        raw = jdai.load(f, decode=False)
        assert (
            list(raw["img"]["_ArrayChunks_"]) == [32, 32, 32]
            and "_ArrayChunks_" not in raw["small"]
        )
        same(big, jdai.load(f)["img"])
        same(arrs[0], jdai.load(f)["small"])
        assert np.array_equal(jdai.load_region(f, "img", (slice(None), 70)), big[:, 70])
        jdai.update(f, "img", big + 1, compression="zstd", shuffle=-1, chunks=ch)
        assert np.array_equal(jdai.load_region(f, "img", (5, slice(None), 3)), big[5, :, 3] + 1)
    with pytest.raises(ValueError):
        jdai.dumps(big, compression="zstd", chunks="tiles")
    # the index points at each chunk, and the constant tiles of the padding are numbers
    jdai.save(
        {"img": arrs[3]},
        f,
        compression="zstd",
        compress_min=0,
        chunks={"shape": [8, 8, 8], "index": True, "constants": True},
    )
    raw = jdai.load(f, decode=False)["img"]
    data = open(f, "rb").read()
    at = data.index(b"U\x0e_ArrayZipData_") + 16
    assert data[at : at + 1] == b"[" and data[at + int(raw["_ArrayChunkIndex_"][-1])] == ord("]")
    assert all(data[at + int(o)] in b"[lUiIDd" for o in raw["_ArrayChunkIndex_"][:-1])
    assert any(not hasattr(z, "dtype") for z in raw["_ArrayZipData_"])
    assert raw["_ArrayChunkIndex_"].dtype == np.uint32
    # saved again undecoded, as a member, deeper and as the root: the index of the new places
    raw["_ArrayChunkIndex_"] = np.zeros(len(raw["_ArrayChunkIndex_"]), "u8")
    for doc in ({"img": raw, "z": 1}, {"a": {"img": raw}}, {"a": [1, {"img": raw}]}, raw):
        for slack in (0, 16):
            b = jdai.dumps(doc, encode=False, chunks={"shape": [8, 8, 8], "slack": slack})
            y = jdai.loads(b, decode=False)
            while "_ArrayChunkIndex_" not in y:
                y = y["img"] if "img" in y else y["a"][1] if isinstance(y["a"], list) else y["a"]
            at = b.index(b"U\x0e_ArrayZipData_") + 16
            ix = [int(o) for o in y["_ArrayChunkIndex_"]]
            assert (
                b[at + ix[-1] : at + ix[-1] + 2] == b"]}" and ix[0] == 1 and ix == sorted(set(ix))
            )
            assert all(b[at + o] in b"[lUiIDduZ" for o in ix[:-1])


def test_update_region_in_place(tmp_path):
    """jdai.update_region and jdai.update on N-D tiles: chunks rewritten in their slots when they fit
    (file size and table unchanged), else the member rewritten whole; values always right"""
    g = np.meshgrid(*[np.linspace(0, 3, n) for n in (40, 50, 30)], indexing="ij")
    rng = np.random.default_rng(5)
    for a in (
        (np.sin(g[0]) * np.cos(g[1]) * 100).astype(np.float32),
        np.asfortranarray(np.sin(g[0]) * np.cos(g[2])),
        ((np.sin(g[0]) + 1j * np.cos(g[1])) * 10).astype(np.complex64),
    ):
        for ch in ({"shape": [16, 16, 16], "index": True, "slack": 16}, {"shape": [16, 16, 16]}):
            f = str(tmp_path / "u.pmat")
            ref = a.copy()
            jdai.save(
                {"img": a, "note": "x"},
                f,
                compression="zstd",
                shuffle=-1,
                compress_min=0,
                chunks=ch,
            )
            size, table = os.path.getsize(f), jdai.mmap(f)
            r = (slice(3, 9), 5, slice(None))
            val = (ref[r] * 1.01 + 1).astype(a.dtype)

            def locators():
                return [e for e in jdai.mmap(f) if e[0] != "ReferenceFileBytes"]

            assert jdai.update_region(f, "img", r, val)
            ref[r] = val
            assert locators() == [e for e in table if e[0] != "ReferenceFileBytes"]
            noise = rng.standard_normal((16, 16, 16)) * 1e3
            noise = (noise + 1j * noise if np.iscomplexobj(a) else noise).astype(a.dtype)
            # too big for its slot: moved to a replacement record ({"_DataReplace_": "$k"} in the slot)
            before = os.path.getsize(f)
            assert jdai.update_region(f, "img", (slice(0, 16),) * 3, noise)
            ref[:16, :16, :16] = noise
            grown = os.path.getsize(f)
            assert (
                grown < before + noise.nbytes * 17 // 16 + 4096
            )  # one chunk (and its slack), not the member
            noise2 = (noise * 0.9).astype(a.dtype)  # the moved chunk again: in its record
            assert jdai.update_region(f, "img", (slice(0, 16),) * 3, noise2)
            ref[:16, :16, :16] = noise2
            assert os.path.getsize(f) == grown
            jdai.update_region(f, "img", (1, 2, 3), 7)  # after a move, still tiled
            ref[1, 2, 3] = 7
            w = jdai.load(f)
            same(ref, w["img"])
            assert w["note"] == "x"
            assert np.array_equal(jdai.load_region(f, "img", r), ref[r])
            ref[0, 0, 0] += 1
            jdai.update(f, "img", ref, compression="zstd", shuffle=-1, compress_min=0, chunks=ch)
            same(ref, jdai.load(f)["img"])
    with pytest.raises(ValueError):
        f = str(tmp_path / "plain.pmat")
        jdai.save({"img": np.zeros((4, 4, 4))}, f)
        jdai.update_region(f, "img", (0,), 1)


def test_repack(tmp_path):
    """jdai.repack: moved chunks and members put back, what updates left behind dropped, nothing
    decoded; jdai.update(..., repack=share) does it when that share of the file is moved data"""
    rng = np.random.default_rng(2)
    g = np.meshgrid(*[np.linspace(0, 3, n) for n in (48, 48, 48)], indexing="ij")
    a = (np.sin(g[0]) * np.cos(g[1]) * 100).astype(np.float32)
    a[:16, :16, :16] = 0
    f = str(tmp_path / "v.pmat")
    jdai.save(
        {"img": a, "note": "x"},
        f,
        compression="zstd",
        shuffle=-1,
        compress_min=0,
        chunks={"shape": [16, 16, 16], "index": True, "constants": True},
    )
    for i in range(3):
        b = (slice(16 * i, 16 * i + 16), slice(16, 32), slice(0, 16))
        a[b] = (rng.standard_normal((16, 16, 16)) * 1e3).astype(np.float32)
        jdai.update_region(f, "img", b, a[b])
    assert jdai.moved_fraction(f) > 0
    before, after = jdai.repack(f)
    assert after < before and os.path.getsize(f) == after and jdai.moved_fraction(f) == 0
    assert b"_DataReplace" not in open(f, "rb").read()
    same(a, jdai.load(f)["img"])
    assert jdai.load(f)["note"] == "x"
    raw = jdai.load(f, decode=False)["img"]
    assert "_ArrayChunkIndex_" in raw and any(
        not hasattr(z, "dtype") for z in raw["_ArrayZipData_"]
    )
    a[20:24] *= 1.01
    size = os.path.getsize(f)
    assert (
        jdai.update_region(f, "img", (slice(20, 24),), a[20:24]) and os.path.getsize(f) == size
    )  # fresh slack
    g2 = str(tmp_path / "copy.pmat")
    jdai.repack(f, out=g2, slack=0)
    same(a, jdai.load(g2)["img"])
    # members: representations kept (lists stay lists), moved values put back; JSON too
    for ext in ("pmat", "jmat"):
        m = str(tmp_path / ("m." + ext))
        jdai.save(
            {
                "a": list(range(20)),
                "b": "keep",
                "c": [{"x": 1}, {"x": 2}],
                "t": np.arange(5, dtype=np.int16),
            },
            m,
        )
        for k in range(3):
            jdai.update(m, "a", list(range(40 + 20 * k)))
        mid = jdai.load(m)
        jdai.repack(m)
        out = jdai.load(m)
        assert {k: type(v) for k, v in out.items()} == {k: type(v) for k, v in mid.items()}
        assert (
            out["a"] == list(range(80))
            and out["c"] == [{"x": 1}, {"x": 2}]
            and b"_DataReplace" not in open(m, "rb").read()
        )
    m = str(tmp_path / "auto.pmat")
    jdai.save({"a": list(range(20)), "b": "keep"}, m)
    for k in range(6):
        jdai.update(m, "a", list(range(40 + 30 * k)), repack=0.3)
        assert jdai.moved_fraction(m) <= 0.3
    assert jdai.load(m)["a"] == list(range(190))


def test_yaml_round_trip(tmp_path):
    """YAML (experimental): files and strings, numpy arrays through the JData annotations"""
    d = {
        "name": "jdai test",
        "n": 3,
        "flag": True,
        "none": None,
        "list": [1, 2, 3],
        "records": [{"id": 1, "v": "a"}, {"id": 2, "v": "b"}],
        "tricky": ["yes", "1e5", "a: b", "x #y", ""],
        "m": np.arange(12, dtype=np.int32).reshape(3, 4),
        "c": np.array([1 + 2j, 3 - 4j]),
        "nan": float("nan"),
    }
    p = str(tmp_path / "t.yaml")
    jdai.save(d, p)
    for back in (jdai.load(p), jdai.loads(open(p).read(), format="yaml")):
        assert (
            back["name"] == "jdai test"
            and back["n"] == 3
            and back["flag"] is True
            and back["none"] is None
        )
        assert back["list"] == [1, 2, 3] and back["records"][1]["v"] == "b"
        assert back["tricky"] == d["tricky"]
        assert back["m"].dtype == np.int32 and np.array_equal(back["m"], d["m"])
        assert np.array_equal(back["c"], d["c"]) and math.isnan(back["nan"])
    t = jdai.dumps({"x": [1, 2]}, format="yaml")
    assert isinstance(t, str) and t == "x: [1, 2]\n"
    z = jdai.dumps(
        {"a": np.random.default_rng(0).random((20, 20))}, format="yaml", compression="zlib"
    )
    assert "_ArrayZipData_" in z and np.array_equal(
        jdai.loads(z, format="yaml")["a"].shape, (20, 20)
    )


def test_yaml_found_by_its_bytes(tmp_path):
    assert jdai.loads(b"a: 1\nb: [x, y]\n") == {"a": 1, "b": ["x", "y"]}
    assert jdai.loads(b"\xef\xbb\xbfa: 1\n") == {"a": 1}
    assert jdai.loads("- 1\n- two\n") == [1, "two"]
    assert jdai.loads(b"---\nk: v\n") == {"k": "v"}
    assert jdai.loads(b"{a: 1}") == {"a": 1}
    assert jdai.loads(b'{"a": 1}') == {"a": 1}
    p = tmp_path / "settings.cfg"
    p.write_bytes(b"# a comment\nname: jdai\n")
    assert jdai.load(str(p)) == {"name": "jdai"}


def test_byte_stream_round_trips_in_every_format():
    data = bytes([0, 1, 0x7F, 0x80, 0xFF])
    obj = {
        "b": {"_ByteStream_": np.frombuffer(data, dtype=np.uint8)},
        "l": [{"_ByteStream_": data}, {"_ByteStream_": data}],
    }
    for fmt in ("bjdata", "json", "yaml", "ubjson", "msgpack"):
        back = jdai.loads(jdai.dumps(obj, format=fmt), format=fmt)
        assert back == {"b": data, "l": [data, data]}, fmt
    assert '"_ByteStream_":"AAF/gP8="' in jdai.dumps(obj, format="json")
    # as jdai 0.2.0 wrote it: the payload annotated
    old = (
        b'{"b":{"_ByteStream_":{"_ArrayType_":"uint8","_ArraySize_":[3],"_ArrayData_":[97,98,99]}}}'
    )
    assert jdai.loads(old) == {"b": b"abc"}


def test_bytes_round_trip_in_every_format():
    data = bytes(range(256)) * 3
    for fmt in ("bjdata", "json", "yaml", "ubjson", "msgpack"):
        for compression in (None, "zlib"):
            back = jdai.loads(
                jdai.dumps({"b": data}, format=fmt, compression=compression), format=fmt
            )
            assert back == {"b": data}, (fmt, compression)
    assert '"_ArrayType_":"byte"' in jdai.dumps({"b": b"abc"}, format="json")
    assert (
        jdai.loads(b'{"_ArrayType_":"byte","_ArraySize_":[3],"_ArrayData_":[97,98,99]}') == b"abc"
    )


def test_char_data_are_utf8_bytes():
    def text(data, size):
        doc = {"_ArrayType_": "char", "_ArraySize_": [1, size], "_ArrayData_": data}
        return jdai.loads(jdai.dumps(doc, format="json"))

    # the spec's char: the UTF-8 bytes of the text (a, e-acute, b, an emoji: 8 bytes)
    assert text([97, 195, 169, 98, 240, 159, 152, 128], 8) == "a\u00e9b\U0001f600"
    # not UTF-8 (earlier jsonlab in MATLAB): one code point per element, UTF-16 pairs joined
    assert text([97, 233, 98, 55357, 56832], 5) == "a\u00e9b\U0001f600"
    assert text([99, 97, 102, 233], 4) == "caf\u00e9"
    assert text([55357, 120], 2) == "\ufffdx"


def test_yaml_reading():
    """YAML syntax: block scalars, anchors and merge keys, flow over lines, several documents"""
    t = "a: |\n  one\n  two\nb: >\n  x\n  y\nbase: &b {k: 1}\nm:\n  <<: *b\n  j: 2\nf: [1,\n    2]\n"
    v = jdai.loads(t, format="yaml")
    assert v["a"] == "one\ntwo\n" and v["b"] == "x y\n"
    assert v["m"] == {"k": 1, "j": 2} and v["f"] == [1, 2]
    assert jdai.loads("---\na: 1\n---\nb: 2\n", format="yaml") == [{"a": 1}, {"b": 2}]
    with pytest.raises(ValueError):
        jdai.loads("a: [1, 2\n", format="yaml")


@pytest.mark.parametrize("ext", ["bjd", "pmat"])
def test_aligned_zero_copy_views(tmp_path, ext):
    """align=64: every uncompressed array of the file starts at a multiple of 64 bytes, so the views
    load(view=True) gives are aligned (and so are the DLPack tensors numpy makes of them)"""
    rng = np.random.default_rng(3)
    d = {
        "a": rng.random(1000),
        "key_of_odd_length": np.arange(693, dtype=np.int16).reshape(7, 9, 11),
        "f": np.asfortranarray(rng.random((5, 6))),
        "n": {"w": np.arange(10, dtype=np.uint64), "s": "x"},
        "l": [np.arange(13, dtype=np.int32), "y"],
    }
    f = tmp_path / ("al." + ext)
    jdai.save(d, f, align=64)
    v = jdai.load(f, view=True)
    arrs = [v["a"], v["key_of_odd_length"], v["f"], v["n"]["w"], v["l"][0]]
    assert all(a.flags.aligned and a.ctypes.data % 64 == 0 for a in arrs)
    assert all(
        np.array_equal(a, b)
        for a, b in zip(arrs, [d["a"], d["key_of_odd_length"], d["f"], d["n"]["w"], d["l"][0]])
    )
    t = np.from_dlpack(v["a"])
    assert np.shares_memory(t, v["a"])
    assert jdai.loads(jdai.dumps(d, align=64))["f"].flags.f_contiguous
    jdai.save(d, f, align=0)
    u = jdai.load(f, view=True)  # without: the arrays start wherever their headers end
    assert any(
        a.ctypes.data % 8 for a in (u["a"], u["key_of_odd_length"], u["f"], u["n"]["w"], u["l"][0])
    )


def test_values_with_dlpack_only():
    """objects that offer __dlpack__ (PyTorch, JAX ... tensors) are stored through a numpy view;
    those that refuse it (on a GPU) through __array__"""
    x = np.random.default_rng(4).random((4, 5))

    class OnlyDLPack:
        def __dlpack__(self, **kw):
            return x.__dlpack__(**kw)

        def __dlpack_device__(self):
            return x.__dlpack_device__()

    class OnDevice:
        def __dlpack__(self, **kw):
            raise BufferError("not in host memory")

        def __dlpack_device__(self):
            return (2, 0)

        def __array__(self, dtype=None, copy=None):
            return np.arange(3.0)

    assert np.array_equal(jdai.loads(jdai.dumps({"t": OnlyDLPack()}))["t"], x)
    assert np.array_equal(jdai.loads(jdai.dumps({"t": OnDevice()}))["t"], np.arange(3.0))


def _same(a, b):
    # (iterative: Python's own == recurses, and stops at its recursion limit)
    st = [(a, b)]
    while st:
        x, y = st.pop()
        if isinstance(x, dict):
            if not isinstance(y, dict) or list(x) != list(y):
                return False
            st.extend((x[k], y[k]) for k in x)
        elif isinstance(x, list):
            if not isinstance(y, list) or len(x) != len(y):
                return False
            st.extend(zip(x, y))
        elif x != y:
            return False
    return True


def test_deep_nesting_on_a_small_stack_thread():
    # 1000 levels (the limit is 1024) convert on a 256 KiB thread: past 32 levels a conversion
    # continues on a new stack, with the GIL, when the thread's own runs low
    import threading

    def nested(kind, n):
        v = [1]
        for _ in range(n):
            v = {"a": v} if kind == "dict" else [v]
        return v

    out = []

    def work():
        try:
            for kind in ("dict", "list"):
                v = nested(kind, 1000)
                for fmt in ("bjdata", "json", "msgpack", "yaml"):
                    for enc in (True, False):
                        w = jdai.loads(jdai.dumps(v, format=fmt, encode=enc), format=fmt)
                        assert _same(w, v), (kind, fmt, enc)
                assert _same(jdai.decode(jdai.encode(v)), v)
            with pytest.raises(ValueError, match="deeper than"):
                jdai.dumps(nested("list", 1030))  # an error raised on the new stack
            out.append("ok")
        except BaseException as e:  # (reported by the test thread)
            out.append(repr(e))

    old = threading.stack_size(256 << 10)
    try:
        t = threading.Thread(target=work)
        t.start()
        t.join()
    finally:
        threading.stack_size(old)
    assert out == ["ok"]


def test_half_complex_arrays():
    # half-precision complex arrays come back as complex64 with the values of the double ones,
    # in either order (the widened values overran a float array of n, not 2n, elements)
    for order in ("c", "r"):
        doc = (
            '{"_ArrayType_":"%s","_ArraySize_":[2,3],"_ArrayOrder_":"%s","_ArrayIsComplex_":true,'
            '"_ArrayData_":[[1,2,3,4,5,6],[7,8,9,10,11,12]]}'
        )
        a = jdai.loads(doc % ("half", order), format="json")
        junk = [bytearray(b"\xaa" * 32) for _ in range(2000)]
        assert a.dtype == np.complex64
        assert a.tolist() == jdai.loads(doc % ("double", order), format="json").tolist()
        del junk


def test_a_path_like_may_give_bytes(tmp_path):
    # os.PathLike's __fspath__ may return bytes (str() of them made "b'...'", not the path)
    p = tmp_path / "x.json"
    jdai.save({"a": 1}, str(p))

    class BytesPath:
        def __fspath__(self):
            return os.fsencode(str(p))

    assert jdai.load(BytesPath()) == {"a": 1}
    assert jdai.load(os.fsencode(str(p))) == {"a": 1}


def test_option_and_argument_errors(tmp_path):
    # options the module refuses, and arguments of the wrong type
    v = {"a": np.arange(6.0).reshape(2, 3), "s": "x"}
    for bad in (
        dict(order="Z"),
        dict(soa="sideways"),
    ):
        with pytest.raises(ValueError):
            jdai.loads(jdai.dumps(v), **bad)
    for bad in (
        dict(compression=[]),
        dict(compression=["zlib", "nosuch"]),
        dict(soa="diagonal"),
        dict(nonfinite="maybe"),
    ):
        with pytest.raises(ValueError):
            jdai.dumps(v, **bad)
    with pytest.raises(TypeError):
        jdai.loads(12345)
    with pytest.raises(TypeError):
        jdai.load(3.5)

    class BadPath:
        def __fspath__(self):
            return 7

    with pytest.raises(TypeError):
        jdai.load(BadPath())

    class BadReader:
        def read(self):
            return 12

    with pytest.raises(TypeError):
        jdai.load(BadReader())


def test_paths_options_and_extensions(tmp_path):
    v = {
        "a": np.arange(24, dtype=np.int16).reshape(2, 3, 4),
        "t": [1.5, float("nan"), float("inf")],
    }
    # a path as bytes, through __fspath__ returning bytes, and a file object of str
    p = tmp_path / "x.json"
    jdai.save(v, str(p))

    class BytesPath:
        def __fspath__(self):
            return os.fsencode(str(p))

    a = jdai.load(BytesPath())
    assert np.array_equal(a["a"], v["a"])
    assert np.array_equal(jdai.load(io.StringIO(p.read_text()))["a"], v["a"])
    # compression as a list of codecs (applied in turn), chunks as one number, soa as a bool,
    # indent as a string and as 0, nonfinite as null and literal, msgpack by its short name
    b = jdai.dumps(v, compression=["zlib", "base64"], compress_min=0)
    assert np.array_equal(jdai.loads(b)["a"], v["a"])
    b = jdai.dumps(v, compression="zlib", compress_min=0, chunks=2)
    assert np.array_equal(jdai.loads(b)["a"], v["a"])
    recs = [{"x": i, "y": float(i)} for i in range(5)]
    for soa in (True, False):
        assert jdai.loads(jdai.dumps(recs, soa=soa)) == recs
    t = jdai.dumps(v, format="json", indent="\t")
    assert "\t" in t
    t0 = jdai.dumps(v, format="json", indent=0)
    assert "\n" in t0 and "\n " not in t0
    assert "null" in jdai.dumps({"t": [float("nan")]}, format="json", nonfinite="null")
    assert "NaN" in jdai.dumps({"t": [float("nan")]}, format="json", nonfinite="literal")
    m = jdai.dumps(v, format="msgpack")
    assert np.array_equal(jdai.loads(m, format="msgpack")["a"], v["a"])
    # an extension value: its type and data are read and written as attributes
    e = jdai.Extension(3, b"ab")
    e.type = 9
    e.data = b"xyz"
    assert e.type == 9 and e.data == b"xyz" and "9" in repr(e)
    back = jdai.loads(jdai.dumps({"e": e}))
    assert back["e"] == e


def test_region_errors(tmp_path):
    p = tmp_path / "r.jdb"
    a = np.arange(100, dtype=np.float32).reshape(10, 10)
    jdai.save({"a": a, "s": "text"}, str(p), compression="zlib", compress_min=0, chunks=[5, 5])
    assert np.array_equal(jdai.load_region(str(p), "a", (slice(2, 7), slice(1, 9))), a[2:7, 1:9])
    # an integer index drops its axis, as numpy's does
    r = jdai.load_region(str(p), "a", (3, slice(None)))
    assert r.shape == (10,) and np.array_equal(r, a[3])
    with pytest.raises(KeyError):
        jdai.load_region(str(p), "missing", (slice(0, 1), slice(0, 1)))
    with pytest.raises((IndexError, ValueError)):
        jdai.load_region(str(p), "a", (slice(0, 1), slice(0, 1), slice(0, 1)))
    with pytest.raises((IndexError, ValueError)):
        jdai.load_region(str(p), "a", (12, slice(0, 1)))
    # a file saved without a table has none to read; a scan finds its members
    assert jdai.mmap(str(p)) is None
    assert isinstance(jdai.mmap(str(p), scan=True), list)


def test_mmap_tables_from_sidecar_files(tmp_path):
    # a table in a file next to the data (data.json.jmmap as JSON, data.bjd.bmmap as BJData)
    # is the table of a file that has none of its own
    for ext, side, fmt in ((".json", ".jmmap", "json"), (".bjd", ".bmmap", "bjdata")):
        p = tmp_path / ("data" + ext)
        jdai.save({"a": [1, 2, 3], "b": {"c": "x"}}, str(p))
        assert jdai.mmap(str(p)) is None
        table = jdai.mmap(str(p), scan=True)
        assert isinstance(table, list) and len(table) > 0
        sidecar = tmp_path / ("data" + ext + side)
        if fmt == "json":
            sidecar.write_text(jdai.dumps(table, format="json"))
        else:
            sidecar.write_bytes(jdai.dumps(table, format="bjdata"))
        assert jdai.mmap(str(p)) == table
        # a sidecar that is not a table is no table
        sidecar.write_bytes(b"not a table")
        assert jdai.mmap(str(p)) is None


def test_numpy_scalars_big_ints_and_region_updates(tmp_path):
    # numpy scalars of every type, as values and in lists
    for x in (
        np.int8(-3),
        np.uint8(200),
        np.int16(-300),
        np.uint16(60000),
        np.int32(-7),
        np.uint32(4000000000),
        np.int64(-5),
        np.uint64(2**63 + 1),
        np.float16(1.5),
        np.float32(2.5),
        np.float64(3.25),
        np.bool_(True),
    ):
        for fmt in ("bjdata", "json", "msgpack"):
            back = jdai.loads(jdai.dumps({"x": x, "l": [x, x]}, format=fmt), format=fmt)
            assert back["x"] == x and list(back["l"]) == [x, x], (x, fmt)
    # integers of every BJData width
    ints = [
        0,
        255,
        256,
        -129,
        65535,
        65536,
        4294967295,
        4294967296,
        -(2**40),
        2**63 - 1,
        2**64 - 1,
    ]
    assert jdai.loads(jdai.dumps(ints)) == ints
    # region updates: a stepped slice is refused, an empty region writes nothing, an array
    # that is not stored in tiles is refused (jdai.update rewrites it)
    p = tmp_path / "u.pmat"  # (a JSON-Mmap table: regions are updated in place)
    a = np.arange(100, dtype=np.float32).reshape(10, 10)
    jdai.save({"a": a}, str(p), compression="zlib", compress_min=0, chunks=[5, 5])
    with pytest.raises((IndexError, ValueError)):
        jdai.update_region(
            str(p), "a", (slice(0, 10, 2), slice(0, 2)), np.zeros((5, 2), np.float32)
        )
    jdai.update_region(str(p), "a", (slice(3, 3), slice(0, 2)), np.zeros((0, 2), np.float32))
    assert np.array_equal(jdai.load(str(p))["a"], a)
    q = tmp_path / "plain.pmat"
    jdai.save({"a": a}, str(q))
    with pytest.raises(ValueError, match="not an array stored in N-D tiles"):
        jdai.update_region(str(q), "a", (slice(1, 3), slice(2, 4)), np.full((2, 2), -1, np.float32))


def test_invalid_utf8_round_trips_in_every_format():
    # A string holding bytes that are not UTF-8, as a value and inside an array:
    # the bytes must survive the round trip exactly, as C++'s std::string keeps
    # them (a value must never be written as "" or as U+FFFD).
    val = "a\udcffb"  # holds 0xff
    arr = ["x\udcfey", "plain"]  # holds 0xfe
    for fmt in ("bjdata", "ubjson", "msgpack"):
        out = jdai.dumps(val, format=fmt)
        assert b"\xff" in out, fmt
        assert jdai.loads(out, format=fmt) == val
        out = jdai.dumps(arr, format=fmt)
        assert b"\xfe" in out, fmt
        assert jdai.loads(out, format=fmt) == arr
    # JSON: dumps returns the text, whose raw bytes surrogateescape reveals
    out = jdai.dumps(val, format="json")
    assert b"\xff" in out.encode("utf-8", "surrogateescape")
    assert jdai.loads(out, format="json") == val
    out = jdai.dumps(arr, format="json")
    assert b"\xfe" in out.encode("utf-8", "surrogateescape")
    assert jdai.loads(out, format="json") == arr


def test_invalid_utf8_object_keys_round_trip_exactly():
    # An object key keeps its bytes (as C++'s std::string key does): a key
    # holding bytes that are not UTF-8 survives the round trip exactly, and two
    # keys differing only in that byte stay distinct -- a lossy comparison
    # would make "a\xff" and "a\xfe" equal and collapse them. The Python side
    # decodes and encodes keys with surrogateescape, the mirror of values.
    v = {
        "a\udcff": 1,  # top level, holds 0xff
        "a\udcfe": 2,  # top level, adjacent, differs only in that byte (0xfe)
        "n": {"x\udcffy": 3, "xy": 4},  # nested, beside a valid key
    }
    for fmt in ("bjdata", "ubjson", "msgpack", "json"):
        out = jdai.dumps(v, format=fmt)
        back = jdai.loads(out, format=fmt)
        assert back == v, fmt
        assert list(back.keys()) == ["a\udcff", "a\udcfe", "n"], fmt
        assert back["a\udcff"] == 1 and back["a\udcfe"] == 2, fmt
        assert back["n"]["x\udcffy"] == 3 and back["n"]["xy"] == 4, fmt
        # the raw bytes are in the file, not U+FFFD
        raw = out if isinstance(out, bytes) else out.encode("utf-8", "surrogateescape")
        assert b"\xff" in raw and b"\xfe" in raw, fmt


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("compression", ["labelac", "slabelac"])
def test_label_codec_round_trip(fmt, compression):
    # label arrays: values that fit the dtype, a few distinct labels (slabelac
    # wants sparse regions, labelac the neighbours' contexts), element sizes
    # the codecs take (1, 2, 4 bytes). The round trip is checked against the
    # original data, not only against the C++ bytes: both sides can be wrong
    # the same way — C++'s slabelac decodes a stream of 65536 labels to zeros,
    # which this build refuses to write.
    v = {
        "u8": (np.arange(400) % 7).astype(np.uint8).reshape(20, 20),
        "u16": (np.arange(500) % 5).astype(np.uint16),
        "i32": (np.arange(1000) % 13).astype(np.int32).reshape(10, 100),
    }
    text = jdai.dumps(v, format=fmt, compression=compression, compress_min=0)
    same(v, jdai.loads(text, format=fmt))


def test_update_region_rewrite_writes_only_the_region(tmp_path):
    """When a changed tile outgrows its slot, update_region rewrites the member whole with the
    values in the region only (a block, or a scalar broadcast over it), not over the whole array;
    and repack=share (as the C++ binding names it) then repacks the file"""
    g = np.meshgrid(*[np.linspace(0, 3, n) for n in (48, 48, 48)], indexing="ij")
    noise = np.random.default_rng(2).standard_normal((16, 16, 16)).astype(np.float32) * 1e3
    for ch in ({"shape": [16, 16, 16]}, {"shape": [16, 16, 16], "index": True, "constants": True}):
        for value in (noise, np.float32(7)):
            a = (np.sin(g[0]) * np.cos(g[1]) * 100).astype(np.float32)
            a[:16, :16, :16] = 0
            f = str(tmp_path / "w.pmat")
            jdai.save(
                {"img": a, "note": "x"},
                f,
                compression="zstd",
                shuffle=-1,
                compress_min=0,
                chunks=ch,
            )
            b = (slice(0, 16),) * 3
            a[b] = value
            if value is noise:
                assert not jdai.update_region(f, "img", b, value)  # rewritten, not in place
            else:
                jdai.update_region(f, "img", b, value)
            same(a, jdai.load(f)["img"])
            assert jdai.load(f)["note"] == "x"
    a = (np.sin(g[0]) * np.cos(g[1]) * 100).astype(np.float32)
    a[:16, :16, :16] = 0
    f = str(tmp_path / "r.pmat")
    jdai.save(
        {"img": a},
        f,
        compression="zstd",
        shuffle=-1,
        compress_min=0,
        chunks={"shape": [16, 16, 16]},
    )
    assert not jdai.update_region(f, "img", (slice(0, 16),) * 3, noise, repack=1e-6)
    assert jdai.moved_fraction(f) == 0  # moved, then repacked


def test_half_complex_arrays_own_their_data():
    # half-precision complex arrays come back as complex64, in an array that owns its memory
    # (they wrapped a buffer freed on return: the first values were garbage)
    for order in ("c", "r"):
        doc = (
            '{"_ArrayType_":"%s","_ArraySize_":[2,3],"_ArrayOrder_":"%s","_ArrayIsComplex_":true,'
            '"_ArrayData_":[[1,2,3,4,5,6],[7,8,9,10,11,12]]}'
        )
        a = jdai.loads(doc % ("half", order), format="json")
        junk = [bytearray(b"\xaa" * 32) for _ in range(2000)]  # reuse freed memory, if any
        assert a.dtype == np.complex64 and a.flags["OWNDATA"]
        assert a.tolist() == jdai.loads(doc % ("double", order), format="json").tolist()
        del junk


def test_set_buffer_cache():
    # what freed large arrays keep: any limit, the same values
    a = np.arange(1 << 20, dtype="f8")
    b = jdai.dumps({"a": a}, compression="zstd")
    try:
        for most in (0, 16 << 20, 256 << 20):
            jdai.set_buffer_cache(most)
            for _ in range(3):
                assert np.array_equal(jdai.loads(b)["a"], a)
    finally:
        jdai.set_buffer_cache(256 << 20)

@pytest.mark.parametrize("codec", ["lz4", "zlib", "zstd", "base64"])
@pytest.mark.parametrize("fmt", ["bjdata", "json", "msgpack"])
def test_mostly_constant_volume_loads(codec, fmt):
    # tiles of one value are a number each: they fill the array, not the codec's few bytes
    a = np.zeros((256, 256, 256), "u1")
    a[:32, :32, :32] = np.random.default_rng(0).integers(0, 255, (32, 32, 32))
    for shape in ([32, 32, 32], [32, 32]):
        for x in (a, np.full_like(a, 7)):
            b = jdai.dumps({"a": x}, format=fmt, compression=codec, chunks={"shape": shape, "constants": True})
            assert np.array_equal(jdai.loads(b, format=fmt)["a"], x)


def test_text_columns_beside_several_arrays_are_enumerations():
    # (the arrays are compressed side by side; the text columns beside them once stayed lists)
    d = {"a": np.arange(1000.0), "b": np.arange(1000.0) * 2, "t": ["x", "y", "z", "x"] * 50}
    for fmt in ("bjdata", "json", "msgpack"):
        s = jdai.dumps(d, format=fmt, compression="zlib")
        assert b"_EnumKey_" in (s if isinstance(s, bytes) else s.encode())
        r = jdai.loads(s, format=fmt)
        assert r["t"] == d["t"] and np.array_equal(r["b"], d["b"])


@pytest.mark.parametrize("codec", ["lz4", "zlib", "zstd", "base64"])
@pytest.mark.parametrize("fmt", ["bjdata", "json", "msgpack", "ubjson", "yaml"])
def test_tiles_of_one_special_value(codec, fmt):
    # a tile of NaN or an infinity is a string in JSON ("_NaN_"), and -0.0 is not the integer 0
    values = [np.nan, np.inf, -np.inf, -0.0, 0.0, 3.0, 2.5]
    for t in ("f4", "f8", "c8", "c16"):
        mixed = np.zeros((32 * len(values) + 32, 32), t)
        for k, v in enumerate(values):
            mixed[32 * k : 32 * k + 32] = v
        mixed[-32:] = np.arange(1024).reshape(32, 32)
        for x in [mixed, mixed[:-32], mixed[:128]] + [mixed[32 * k : 32 * k + 32] for k in range(4)] + [
            np.full((1024, 2048), v, t) for v in (np.nan, -np.inf, -0.0)
        ]:
            shape = [32, 32] if x.shape[1] == 32 else [512, 512]
            for ch in ({"shape": shape, "constants": True}, {"shape": shape, "constants": True, "index": True}):
                s = jdai.dumps({"a": x}, format=fmt, compression=codec, compress_min=0, chunks=ch)
                r = jdai.loads(s, format=fmt)["a"]
                assert r.dtype == x.dtype and np.array_equal(r, x, equal_nan=True), (t, x.shape, ch)
                assert np.array_equal(np.signbit(r.real), np.signbit(x.real)), (t, x.shape, ch)


def test_fill_value_of_a_null_tile():
    for text, v in (('"_NaN_"', np.nan), ('"_Inf_"', np.inf), ('"-_Inf_"', -np.inf), ("-0.0", -0.0), ("7", 7.0)):
        s = (
            '{"_ArrayType_":"double","_ArraySize_":[4],"_ArrayChunks_":[2],"_ArrayFillValue_":%s,'
            '"_ArrayZipType_":"base64","_ArrayZipSize_":[1,4],"_ArrayZipData_":[null,1.5]}' % text
        )
        r = np.asarray(jdai.loads(s, format="json"))
        assert np.array_equal(r, [v, v, 1.5, 1.5], equal_nan=True) and np.signbit(r[0]) == np.signbit(v)


def test_special_tiles_are_not_written_as_null(tmp_path):
    # null is an empty tile, which reads as 0: an error, not zeros, and the file there before is left alone
    f = str(tmp_path / "a.json")
    jdai.save({"b": 1}, f)
    ch = {"shape": [32, 32], "constants": True}
    for v in (np.nan, np.inf, -np.inf):
        x = np.random.default_rng(0).normal(size=(64, 32))
        x[:32] = v
        o = dict(compression="zlib", compress_min=0, nonfinite="null")
        for k in ({}, {"indent": 1}):
            with pytest.raises(Exception, match="a tile of one value is NaN"):
                jdai.dumps({"a": x}, format="json", chunks=ch, **o, **k)
        with pytest.raises(Exception, match="a tile of one value is NaN"):
            jdai.save({"a": x}, f, chunks=ch, **o)
        assert jdai.load(f) == {"b": 1}
        # tiles of several values, tiles without constants, the other settings and other formats keep them
        y = x.copy()
        y[0, 0] = 1
        for a, fmt, k in (
            (y, "json", dict(o, chunks=ch)),
            (x, "json", dict(o, chunks={"shape": [32, 32]})),
            (x, "json", dict(o, chunks=ch, nonfinite="literal")),
            (x, "json", dict(o, chunks=ch, nonfinite="jdata")),
            (x, "bjdata", dict(o, chunks=ch)),
        ):
            assert np.array_equal(jdai.loads(jdai.dumps({"a": a}, format=fmt, **k), format=fmt)["a"], a, equal_nan=True)
    # other constant tiles are fine
    z = np.zeros((64, 32))
    assert np.array_equal(jdai.loads(jdai.dumps({"a": z}, format="json", chunks=ch, **o), format="json")["a"], z)
