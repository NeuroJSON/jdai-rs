function compare_loadbj(mexdir, jsonlabdir, outfile)
    % compare_loadbj: dump jdai.loadbj of a set of reference files, canonically, so
    % two builds of jdai_mex (the Rust one and jdi's C++ one) can be diffed.
    %
    %   compare_loadbj(mexdir, jsonlabdir, outfile)
    %
    % Adds mexdir (holding jdai.m + jdai_mex) and jsonlabdir to the path, loads each
    % reference file with jdai.loadbj, and writes a canonical dump of every result to
    % outfile. Run it once per build and diff the two files: identical dumps mean the
    % two MEX files decode the same files the same way.

    addpath(jsonlabdir);
    addpath(mexdir);

    here = fileparts(mfilename('fullpath'));
    root = fullfile(here, '..', '..', '..');          % the jdai-rs repository root
    files = dir(fullfile(root, 'tests', 'reference', 'led-bjdata', 'bjdata', '*.bjd'));
    files = files(~[files.isdir]);

    fid = fopen(outfile, 'w');
    for k = 1:numel(files)
        f = fullfile(files(k).folder, files(k).name);
        fprintf(fid, '=== %s ===\n', files(k).name);
        try
            [data, needdecode] = jdai.loadbj(f);
            fprintf(fid, 'needdecode=%d\n', needdecode);
            dumpval(fid, data, '');
        catch e
            fprintf(fid, 'ERROR %s\n', e.message);
        end
    end
    fclose(fid);
end

% A canonical dump of any value: class, size, then the data (numbers as exact hex,
% structs by field, cells by element), so two loads that are isequal dump alike.
function dumpval(fid, v, indent)
    cls = class(v);
    sz = size(v);
    fprintf(fid, '%s%s [%s]\n', indent, cls, num2str(sz, '%d x '));
    sz = sz(:);
    numel_v = prod(sz);

    switch cls
        case 'double'
            dumpnums(fid, typecast(v(:).', 'uint64'), numel(v));   % exact bits
        case 'single'
            dumpnums(fid, typecast(v(:).', 'uint32'), numel(v));
        case {'int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', 'int64', 'uint64'}
            fprintf(fid, '%s', sprintf('%d ', v(:).'));
            fprintf(fid, '\n');
        case 'logical'
            fprintf(fid, '%s', sprintf('%d ', double(v(:))));
            fprintf(fid, '\n');
        case 'char'
            fprintf(fid, '%s\n', sprintf('%d ', double(v(:))));
        case 'struct'
            fn = fieldnames(v);
            for k = 1:numel(fn)
                fprintf(fid, '%s.%s\n', indent, fn{k});
                dumpval(fid, v.(fn{k}), [indent '  ']);
            end
        case 'cell'
            for k = 1:numel(v)
                fprintf(fid, '%s{%d}\n', indent, k);
                dumpval(fid, v{k}, [indent '  ']);
            end
        otherwise
            fprintf(fid, '%s<%s>\n', indent, cls);
    end
end

function dumpnums(fid, bits, n)
    % the exact bits of n numbers, one per line, so equal values dump equal
    for k = 1:n
        fprintf(fid, '%016x\n', bits(k));
    end
end