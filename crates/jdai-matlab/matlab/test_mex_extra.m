function nbad = test_mex_extra(jsonlabdir)
    % test_mex_extra: jdai_mex against jsonlab's own .m code, over the savers' and loaders'
    % options that test_jdai.m does not reach, and the helpers (zip, unzip, threads, version).
    %
    %   nbad = test_mex_extra(jsonlabdir)
    %
    % Each case runs a jsonlab function with 'Backend','mex' and with 'Backend','m' and
    % compares the results (the text or bytes a saver writes; the value a loader reads). A
    % case jdai refuses with 'jdai:unsupported' is skipped: jsonlab then uses its .m code, as
    % designed. Prints one line per difference and a summary; returns the number of cases
    % that differ or fail. run_mex_tests.sh runs it after test_jdai.m.
    %
    % -- this file is part of jdai-rs

    here = fileparts(mfilename('fullpath'));
    addpath(jsonlabdir);
    addpath(here);
    nbad = 0;
    nsame = 0;
    nskip = 0;

    v = values();
    names = fieldnames(v);

    % ---- savers: each value, each option set, MEX against .m
    savers = {'savejson', 'saveyaml', 'savemsgpack', 'savebj'};
    opts = { {}, {'Compact', 1}, {'ArrayIndent', 0}, {'ArrayToStruct', 1}, {'SingletArray', 1}, ...
             {'SingletCell', 0}, {'NestArray', 1}, {'EmptyArrayAsNull', 1}, {'FloatFormat', '%.5g'}, ...
             {'IntFormat', '%d'}, {'NaN', '"NaN"', 'Inf', '"Infinity"'}, {'Compression', 'zlib'}, ...
             {'Compression', 'zstd'}, {'Compression', 'lz4'}, {'Compression', 'gzip'}, ...
             {'Compression', 'zlib', 'CompressArraySize', 4}, {'UseArrayZipSize', 0}, ...
             {'SoAFormat', 'row'}, {'SoAFormat', 'col', 'SoAThreshold', 0.1}, {'KeepType', 1}, ...
             {'ParseLogical', 1}, {'ForceRootName', 1}, {'Endian', 'B'}, {'PackedArray', 1}, ...
             {'MessagePack', 1}, {'UBJSON', 1}, {'Debug', 1}, {'JSONP', 'cb'}, {'Indent', 4}, ...
             {'Compression', 'labelac'}, {'Compression', 'slabelac'}, {'PreEncode', 0}, ...
             {'Compression', 'zlib', 'CompressArraySize', 0}, {'FloatFormat', '%.3e'}, ...
             {'FloatFormat', '%E'}, {'FloatFormat', '%g'}, {'FlowStyle', 1}, {'IntFormat', '%5d'}, ...
             {'FloatFormat', '%+.4f'}, {'FloatFormat', '% .3f'}, {'FloatFormat', '%-12.3f'}, ...
             {'FloatFormat', '%012.4f'}, {'FloatFormat', '%10.2e'}, {'IntFormat', '%+d'}, {'IntFormat', '%-6d'}, ...
             {'IntFormat', '%06d'}, {'FloatFormat', '%.3f%%'}, {'FloatFormat', 'x%gy'}, {'FloatFormat', '%d'}, ...
             {'FloatFormat', 'abc'}, {'FloatFormat', '%g %g'}, {'Compression', {'zlib', 'lz4'}}};

    for s = 1:numel(savers)
        for k = 1:numel(names)
            for o = 1:numel(opts)
                [st, msg] = compare_save(savers{s}, names{k}, v.(names{k}), opts{o});
                [nsame, nskip, nbad] = tally(st, msg, nsame, nskip, nbad);
            end
        end
    end

    % ---- annotations PackedArray writes as they are, not as typed arrays: an unknown
    % _ArrayType_, an _ArraySize_ that does not match the data
    annots = {struct('x0x5F_ArrayType_', 'quux', 'x0x5F_ArraySize_', [1 3], 'x0x5F_ArrayData_', [1 2 3]), ...
              struct('x0x5F_ArrayType_', 'double', 'x0x5F_ArraySize_', [3 3], 'x0x5F_ArrayData_', [1 2 3]), ...
              struct('x0x5F_ArrayType_', 'double', 'x0x5F_ArraySize_', 'ab', 'x0x5F_ArrayData_', [1 2 3])};

    for t = 1:numel(annots)
        a = [];
        b = [];
        try
            a = savemsgpack('', annots{t}, 'PackedArray', 1, 'Backend', 'mex');
        catch
        end
        try
            b = savemsgpack('', annots{t}, 'PackedArray', 1, 'Backend', 'm');
        catch
        end
        [nsame, nbad] = deal(nsame + isequal(a, b), nbad + ~isequal(a, b));
        if ~isequal(a, b)
            fprintf('test_mex_extra: savemsgpack PackedArray annotation %d: %d vs %d bytes\n', t, numel(a), numel(b));
        end
    end

    % ---- loaders: what each saver writes, read back with each option set
    lopts = { {}, {'SimplifyCell', 0}, {'SimplifyCellArray', 0}, {'FastArrayParser', 0}, ...
              {'JDataDecode', 0}, {'DataReplace', 0}, {'MultiDocument', 1} };
    pairs = {'savejson', 'loadjson'; 'saveyaml', 'loadyaml'; 'savemsgpack', 'loadmsgpack'; 'savebj', 'loadbj'};

    for p = 1:size(pairs, 1)
        for k = 1:numel(names)
            try
                bytes = feval(pairs{p, 1}, names{k}, v.(names{k}), 'Backend', 'm');
            catch
                continue;
            end

            for o = 1:numel(lopts)
                [st, msg] = compare_load(pairs{p, 2}, bytes, lopts{o});
                [nsame, nskip, nbad] = tally(st, [pairs{p, 2} ' of ' names{k} ': ' msg], nsame, nskip, nbad);
            end
        end
    end

    % ---- documents the savers do not write: several JSON documents, a JSON-Mmap table
    texts = {'{"a":1}{"b":[1,2]}', '[1,2,[3,4]]', '{"_ArrayType_":"double","_ArraySize_":[2,2],"_ArrayData_":[1,2,3,4]}', ...
             '{"a":{"_DataReplace_":"$.b"},"b":5}', '{"x":[{"k":1},{"k":2}]}', '[[1,2],[3,4,5]]', '"\u00e9\ud83d\ude00"', ...
             '{"a":[true,false,null]}', '[]', '{}', '1e400', ['{"s":"' char([240 159 152 128 195 169]) '"}'], ...
             ['{"' repmat('n', 1, 70) '":1}'], ...
             '{"_ArrayType_":"double","_ArraySize_":[2,2],"_ArrayIsSparse_":true,"_ArrayData_":[[1,1,2],[1,1,2],[2,3,4]]}', ...
             '{"_ArrayType_":"double","_ArraySize_":[2,2],"_ArrayIsSparse_":true,"_ArrayIsComplex_":true,"_ArrayData_":[[1,1],[1,2],[1,2],[3,4]]}', ...
             '{"_ArrayType_":"logical","_ArraySize_":[2,2],"_ArrayIsSparse_":true,"_ArrayData_":[[1,1],[1,1],[1,1]]}', ...
             '[[1,2],[3,4],[5,6]]', '[[[1,2],[3,4]],[[5,6],[7,8]]]', '[{"a":1},{"a":2,"b":3}]', '[1,"a",[2,3],{"b":4}]', ...
             '[[1.5,2],[true,false]]', '{"c":["ab","cd"]}', '[[],[]]', '{"x":[[1,2,3]]}', ...
             '[9223372036854775807,1]', '[18446744073709551615,2]', '[18446744073709551615,-1]', ...
             '[9007199254740993,1.5]', '[9007199254740993,true]', '[9007199254740993,"a"]', ...
             '[[1,2],9007199254740993]', '[[9007199254740993,1],[2,3]]', '{"a":[9007199254740993,-2]}', ...
             '[123456789012345678901234567890,1]', '123456789012345678901234567890', ...
             '[{"a":9007199254740993},{"a":1}]', '[{"a":[1,2]},{"a":[3,4]}]', '[{"a":1},{"b":2}]', ...
             '[[{"a":1},{"a":2}],[{"a":3},{"a":4}]]', '[{"a":"x"},{"a":"yz"}]', '[{"a":{"b":1}},{"a":{"b":2}}]', ...
             '[["a","b"],["c","d"]]', '[[true,false],[false,true]]', '[[1,2],["a","b"]]', '[[[1],[2]],[[3],[4]]]', ...
             '[{},{}]', '[[],{}]', '[null,1]', '[NaN,1]', '["_NaN_",1]', '[1,[2,[3]]]'};

    for t = 1:numel(texts)
        for o = 1:numel(lopts)
            [st, msg] = compare_load('loadjson', texts{t}, lopts{o});
            [nsame, nskip, nbad] = tally(st, ['loadjson ' texts{t} ': ' msg], nsame, nskip, nbad);
        end
    end

    % ---- BJData the savers do not write: half and char typed arrays, an N-D char array, a
    % string that is not UTF-8, a high-plane character, a long member name, bytes
    bj = {uint8(['[$h#U' 3 0 60 0 64 0 66]), uint8(['[$C#U' 3 'abc']), uint8(['[$C#[$U#U' 2 2 2 'abcd']), ...
          uint8(['SU' 2 255 254]), uint8(['SU' 4 240 159 152 128]), uint8(['{U' 70 repmat('k', 1, 70) 'U' 1 '}']), ...
          uint8(['[$B#U' 3 1 2 3]), uint8(['[$d#[$U#U' 2 2 1 0 0 128 63 0 0 0 64 0 0 64 64 0 0 128 64]), ...
          uint8(['[${U' 1 'a[[UU][UU]]}#U' 2 1:8]), uint8(['[${U' 1 'a[U[UU]]}#U' 2 1:6]), ...
          uint8(['{${U' 1 'a[UU]U' 1 'bT}#U' 2 1:4 'TF']), uint8(['{${U' 1 'a[[UU][UU]]}#U' 2 1:8]), ...
          uint8(['[${U' 1 'aU}#[$U#U' 2 2 2 1:4]), uint8(['[${U' 1 'aUU' 1 'bd}#U' 2 1 0 0 128 63 2 0 0 0 64])};

    for t = 1:numel(bj)
        for o = 1:3
            [st, msg] = compare_load('loadbj', bj{t}, lopts{o});
            [nsame, nskip, nbad] = tally(st, sprintf('loadbj raw %d: %s', t, msg), nsame, nskip, nbad);
        end
    end

    % ---- MessagePack the savers do not write: complex scalars as extensions 8 (two
    % float32) and 9 (two float64), another extension type, a map of mixed values, a list of
    % mixed numbers, a long string and a bin
    f32 = typecast(single([1.5 -2]), 'uint8');
    f64 = typecast([3.25 4], 'uint8');
    mp = {uint8([215 8 f32]), uint8([216 9 f64]), uint8([212 5 1]), ...
          uint8([131 161 'a' 1 161 'b' 203 typecast(2.5, 'uint8') 161 'c' 147 1 2 3]), ...
          uint8([149 1 204 200 209 255 0 203 typecast(1.5, 'uint8') 195]), ...
          uint8([217 40 repmat('x', 1, 40)]), uint8([196 3 1 2 3]), uint8([146 215 8 f32 216 9 f64])};

    for t = 1:numel(mp)
        [st, msg] = compare_load('loadmsgpack', mp{t}, {});
        [nsame, nskip, nbad] = tally(st, sprintf('loadmsgpack raw %d: %s', t, msg), nsame, nskip, nbad);
    end

    try
        [~, ~, mm] = jdai.loadjson('{"a":[1,2,3],"b":"x"}');
        table = jdai.loadjson('{"a":[1,2,3],"b":"x"}', 'MmapOnly', 1);
        if isempty(mm) || isempty(table)
            nbad = nbad + 1;
            fprintf('test_mex_extra: no JSON-Mmap table\n');
        else
            nsame = nsame + 1;
        end
    catch e
        if ~strcmp(e.identifier, 'jdai:unsupported')
            nbad = nbad + 1;
            fprintf('test_mex_extra: MmapOnly: %s\n', e.message);
        end
    end

    % ---- malformed input: an error from both, or the same value
    bad = {'{"a":', '[1,2', '{"a" 1}', 'nul', char([123 34 97 34 58 255 125])};

    for t = 1:numel(bad)
        [st, msg] = compare_load('loadjson', bad{t}, {});
        [nsame, nskip, nbad] = tally(st, ['malformed ' bad{t} ': ' msg], nsame, nskip, nbad);
    end

    % ---- helpers
    try
        n0 = jdai.threads();
        jdai.threads(2);
        assert(jdai.threads() == 2);
        jdai.threads(n0);
        assert(~isempty(jdai.version()) && jdai.available());
        x = uint8(repmat('jdai zip test ', 1, 200));
        for m = {'zlib', 'gzip', 'zstd', 'lz4', 'lz4hc', 'lzma', 'base64'}
            z = jdai.zip(x, m{1});
            assert(isequal(jdai.unzip(z, m{1}), x), m{1});
            z9 = jdai.zip(x, m{1}, 9);
            assert(isequal(jdai.unzip(z9, m{1}), x), m{1});
        end
        nsame = nsame + 1;
    catch e
        nbad = nbad + 1;
        fprintf('test_mex_extra: helpers: %s\n', e.message);
    end

    try
        jdai.unzip(uint8([1 2 3 4 5]), 'zlib');
        nbad = nbad + 1;
        fprintf('test_mex_extra: a damaged zlib stream was accepted\n');
    catch
        nsame = nsame + 1;
    end

    % ---- strict: cases once wrong in jdai-rs's MEX, which must stay right (run_mex_tests.sh
    % fails on any): half arrays (their 2-byte elements were copied as 4-byte singles),
    % lists of integers above 2^53 with small ones (the small ones read as 0, nested rows
    % left as a cell)
    nstrict = 0;
    strict = {{uint8(['[$h#U' 3 0 60 0 64 0 66]), single([1 2 3])}, ...
              {'{"_ArrayType_":"half","_ArraySize_":[2,2],"_ArrayIsComplex_":true,"_ArrayData_":[[1,2,3,4],[5,6,7,8]]}', ...
               single([1 + 5i, 2 + 6i; 3 + 7i, 4 + 8i])}, ...
              {'[9223372036854775807,1]', [uint64(intmax('int64')), uint64(1)]}, ...
              {'[[9007199254740993,1],[2,3]]', [typecast(uint8([1 0 0 0 0 0 32 0]), 'uint64'), 1; 2, 3]}};

    for t = 1:numel(strict)
        try
            if ischar(strict{t}{1})
                got = jdai.loadjson(strict{t}{1});
            else
                got = jdai.loadbj(strict{t}{1});
            end
            ok = isequal(got, strict{t}{2}) && strcmp(class(got), class(strict{t}{2}));
        catch e
            ok = false;
        end
        if ~ok
            nstrict = nstrict + 1;
            fprintf('test_mex_extra: STRICT case %d is wrong\n', t);
        end
    end

    fprintf('test_mex_extra: same %d, skipped %d (jdai:unsupported), differ or fail %d, strict failures %d\n', ...
            nsame, nskip, nbad, nstrict);
end

function v = values()
    v = struct();
    v.scalar = pi;
    v.ints = struct('i8', int8([-1 2]), 'u8', uint8(200), 'i16', int16(-300), 'u16', uint16(60000), 'i32', int32([1; 2]), ...
                    'u32', uint32(4e9), 'i64', int64(-5), 'u64', uint64(7), 's', single([1.5 2.5]));
    v.matrix = reshape(1:12, 3, 4);
    v.cube = reshape(1:24, 2, 3, 4);
    v.logic = [true false; false true];
    v.text = 'hello';
    v.chars = ['ab'; 'cd'];
    v.cells = {1, 'two', [3 4], {5}};
    v.structs = struct('a', {1, 2, 3}, 'b', {'x', 'y', 'z'});
    v.cplx = [1 + 2i, 3 - 4i];
    v.sparse = sparse([1 0 2; 0 0 3]);
    v.special = [NaN Inf -Inf 0];
    v.empty = [];
    v.emptycell = {};
    v.emptystr = '';
    v.nested = struct('inner', struct('deep', struct('x', 1)));
    v.cplxs = single(1 + 2i);
    v.cplxd = 3 - 4i;
    v.cellnum = {1, single(2), int8(3), 4 + 5i, true};
    v.unicode = char([233 26085 8364]);
    v.longstr = repmat('a', 1, 300);
    v.hugestr = repmat('b', 1, 70000);
    v.negint = int8(-100);
    v.bigarr = 1:70000;
    v.labels = uint8(mod(reshape(0:399, 20, 20), 7));
    v.manycells = num2cell(1:20);
    v.infmat = [1 Inf; -Inf NaN];
    v.empties = {[], {}, '', struct([]), zeros(0, 3)};
    v.structchars = struct('s', {['ab'; 'cd'], 'x'});
    v.int64mat = int64([1 -2; 3 4]);
    v.ctrl = char([8 12 9 10 13 1 34 92 97]);
    v.ndchar = reshape('abcdefgh', 2, 2, 2);
    v.ndcell = reshape(num2cell(1:8), 2, 2, 2);
    v.nofields = struct();
    v.nofields2 = repmat(struct(), 1, 2);
    v.emptystructs = struct('a', {});
    v.cplxint = complex(int8([1 2]), int8([3 -4]));
    v.extremes = struct('i64', int64([-9223372036854775807 - 1, 9223372036854775807]), ...
                        'u64', uint64([0 18446744073709551615]), 'i32', int32([-5 70000]), ...
                        'sm', single([1.5 2; 3 4]), 'u16m', uint16([1 2; 3 4]));
    v.annot = struct('x0x5F_ArrayType_', 'int16', 'x0x5F_ArraySize_', [1 3], 'x0x5F_ArrayData_', [1 2 3]);
    v.annotlogic = struct('x0x5F_ArrayType_', 'logical', 'x0x5F_ArraySize_', [2 1], 'x0x5F_ArrayData_', [1 0]);
    for k = 1:20
        v.manyfields.(sprintf('f%02d', k)) = k;
    end
    v.big = rand(20, 30) > 0.5;
    if exist('containers.Map')
        v.map = containers.Map({'k1', 'k2'}, {1, 'v'});
    end
end

function [st, msg] = compare_save(fn, name, x, opt)
    msg = '';
    try
        a = feval(fn, name, x, opt{:}, 'Backend', 'mex');
    catch e
        if strcmp(e.identifier, 'jdai:unsupported')
            st = 1;
        else
            st = 2;
            msg = sprintf('%s %s %s: mex: %s', fn, name, describe(opt), e.message);
        end
        return;
    end
    try
        b = feval(fn, name, x, opt{:}, 'Backend', 'm');
    catch e
        st = 2;
        msg = sprintf('%s %s %s: .m: %s (mex wrote %d bytes)', fn, name, describe(opt), e.message, numel(a));
        return;
    end
    if isequal(a, b)
        st = 0;
        return;
    end
    % different bytes may still be the same document (jdai's own zlib and zstd encoders write
    % other, equally valid streams than the zmat jsonlab uses): read both back with the .m
    % reader and compare the values
    loader = strrep(fn, 'save', 'load');
    try
        va = feval(loader, a, 'Backend', 'm');
        vb = feval(loader, b, 'Backend', 'm');
        if isequaln(va, vb)
            st = 0;
            return;
        end
    catch
    end
    st = 2;
    msg = sprintf('%s %s %s: %d vs %d bytes, first difference at %d', fn, name, describe(opt), numel(a), numel(b), ...
                  firstdiff(a, b));
end

function [st, msg] = compare_load(fn, bytes, opt)
    msg = '';
    ea = '';
    eb = '';
    try
        a = feval(fn, bytes, opt{:}, 'Backend', 'mex');
    catch e
        if strcmp(e.identifier, 'jdai:unsupported')
            st = 1;
            return;
        end
        ea = e.message;
    end
    try
        b = feval(fn, bytes, opt{:}, 'Backend', 'm');
    catch e
        eb = e.message;
    end
    if ~isempty(ea) || ~isempty(eb)
        st = 2 * (isempty(ea) ~= isempty(eb));
        if st
            msg = sprintf('%s: errors differ: mex "%s", .m "%s"', describe(opt), ea, eb);
        end
        return;
    end
    if isequaln(a, b)
        st = 0;
    else
        st = 2;
        msg = sprintf('%s: values differ', describe(opt));
    end
end

function [nsame, nskip, nbad] = tally(st, msg, nsame, nskip, nbad)
    if st == 0
        nsame = nsame + 1;
    elseif st == 1
        nskip = nskip + 1;
    else
        nbad = nbad + 1;
        fprintf('test_mex_extra: %s\n', msg);
    end
end

function s = describe(opt)
    s = '';
    for k = 1:2:numel(opt)
        val = opt{k + 1};
        if isnumeric(val)
            val = num2str(val);
        elseif iscell(val)
            val = ['{' strjoin(val, ',') '}'];
        end
        s = [s opt{k} '=' val ' '];
    end
    s = ['{' strtrim(s) '}'];
end

function k = firstdiff(a, b)
    n = min(numel(a), numel(b));
    k = find(a(1:n) ~= b(1:n), 1);
    if isempty(k)
        k = n + 1;
    end
end
