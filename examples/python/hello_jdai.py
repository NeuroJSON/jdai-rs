# Copyright (c) 2026 Qianqian Fang. All rights reserved.
# Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

"""jdai in a few lines: a document as plain Python objects, written and read as JSON and BJData
text and bytes, members read through a file's JSON-Mmap table, and errors."""

import os
import sys
import tempfile

import numpy as np

import jdai

# a document is plain Python: dicts, lists, strings, numbers, numpy arrays
doc = {
    "name": "scan",
    "subject": {"id": "s01", "age": 31},
    "tags": ["T1", "MNI"],
    "voxel": [1.0, 1.0, 1.5],
    "affine": np.eye(4),
}
doc["subject"]["sex"] = "F"
doc["tags"].append("brain")

# JSON text (numpy arrays as JData annotations) and BJData bytes, and back
text = jdai.dumps(doc, format="json", indent=2)
print(text)
data = jdai.dumps(doc)  # BJData
back = jdai.loads(data)
print("BJData: %d bytes, JSON: %d bytes" % (len(data), len(text)))
print("affine back as", type(back["affine"]).__name__, back["affine"].dtype, back["affine"].shape)
same = (
    back["tags"] == doc["tags"]
    and np.array_equal(back["affine"], doc["affine"])
    and back["subject"] == doc["subject"]
)
print("same:", same)

with tempfile.TemporaryDirectory() as tmp:
    # the format comes from the file name: .json/.jdt JSON, .bjd/.jdb/.pmat BJData, .msgpack ...
    path = os.path.join(tmp, "scan.pmat")  # .pmat: BJData with a JSON-Mmap table
    jdai.save(doc, path)
    print("subject:", jdai.load(path, keys="subject"))  # only that member is parsed
    print("id:", jdai.load(path, keys="$.subject.id"))  # a JSON-Mmap path
    print("two members:", sorted(jdai.load(path, keys=["name", "tags"])))
    jdai.update(path, "name", "scan-2")  # in place, without rewriting the file
    print("updated name:", jdai.load(path, keys="name"))

    # errors: a malformed document is a jdai.JdaiError (a ValueError), an absent member a KeyError
    try:
        jdai.loads(b'{"a": [1, 2', format="json")
    except jdai.JdaiError as e:
        print("JdaiError:", e)
    try:
        jdai.load(path, keys="missing")
    except KeyError as e:
        print("KeyError:", e)

sys.exit(0 if same else 1)
