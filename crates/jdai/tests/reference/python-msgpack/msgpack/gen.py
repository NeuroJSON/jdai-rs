#!/usr/bin/env python3
# Copyright (c) 2026 Qianqian Fang. All rights reserved.
# Proprietary and confidential; see LICENSE in the repository root.
"""MessagePack reference fixtures from Python's msgpack package (Apache-2.0), run as a black box.

1. NAME.msgpack: values packed by msgpack; NAME.json: the same value as JSON (what loadmsgpack
   must read, compared through JSON text).
2. MIMA.mima.msgpack (written by mima's savemsgpack via cases.m) decoded by msgpack into
   MIMA.mima.json, so the test can check mima's writer without Python.
Usage: gen.py MIMA_CLI
"""
import json, math, os, subprocess, sys
import msgpack

here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here)

values = {
    'ints': [0, 1, 127, 128, 255, 256, 65535, 65536, 4294967295, 4294967296, -1, -32, -33, -128, -129, -32768, -32769, -2147483648, -2147483649],
    'floats': [0.5, -1.25, 1e300],
    'float32': None,          # packed by hand below: a float32
    'strings': ['', 'a', 'x' * 31, 'y' * 32, 'z' * 300, 'héllo 世界'],
    'bools': [True, False, None],
    'map': {'a': 1, 'b': [1, 2, 3], 'c': {'d': 'e'}},
    'nested': [[1, 2], [3, 4], [5, 6]],
    'mixed': [1, 'two', [3, 4], {'five': 5}],
    'bigarray': [0] * 65536,
    'bigmap': {('k%05d' % i): i for i in range(20)},
    'bin': b'\x00\x01\x02\xff',
}
for name, v in values.items():
    if name == 'float32':
        data = b'\xca' + __import__('struct').pack('>f', 1.5)
        js = 1.5
    else:
        data = msgpack.packb(v, use_bin_type=True)
        js = list(v) if isinstance(v, bytes) else v
    open(name + '.msgpack', 'wb').write(data)
    open(name + '.json', 'w').write(json.dumps({'v': js}, separators=(',', ':')))

# mima's writer, decoded by msgpack
subprocess.run([sys.argv[1], 'cases.m'], check=True)
for f in sorted(os.listdir('.')):
    if f.endswith('.mima.msgpack'):
        obj = msgpack.unpackb(open(f, 'rb').read(), raw=False, strict_map_key=False)
        def fix(o):
            if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
                return '_NaN_' if math.isnan(o) else ('_Inf_' if o > 0 else '-_Inf_')
            if isinstance(o, list):
                return [fix(x) for x in o]
            if isinstance(o, dict):
                return {str(k): fix(x) for k, x in o.items()}
            return o
        open(f[:-len('.msgpack')] + '.json', 'w').write(json.dumps({'v': fix(obj)}, separators=(',', ':')))
open('versions.txt', 'w').write('Python msgpack %s (Apache-2.0), Python %s\n' % ('.'.join(map(str, msgpack.version)), sys.version.split()[0]))
