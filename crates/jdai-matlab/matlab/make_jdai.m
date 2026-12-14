function make_jdai()
    % make_jdai: build jdai_mex, the MEX file behind the jdai class (jsonlab's
    % compiled backend), from the jdai-matlab Rust crate, for MATLAB or GNU Octave.
    %
    %   make_jdai
    %
    % Builds the Rust static library (cargo build --release -p jdai-matlab) and
    % links the C shim (shim/jdai_mex.c) against it with mex (MATLAB) or
    % mkoctfile (Octave), against the host's own mex.h — so the MEX API's versioned
    % symbol names and the complex-array layout come from the host. The result
    % (jdai_mex.mexa64/.mexw64/.mexmaci64 in MATLAB, jdai_mex.mex in Octave) goes
    % next to this file and jdai.m; put that folder on the path and jsonlab's
    % loadbj/loadjson/loadyaml/loadmsgpack/savebj/savejson/saveyaml/savemsgpack use
    % it (jdai.loadbj(...) and the other methods call it directly).
    %
    % Set TOOLCHAIN_HOME to a directory with rustup/ and cargo-home/ (a cargo whose
    % registry is writable) when the cargo on PATH cannot build; the crate's own
    % build then uses it, as the top-level Makefile does.
    %
    % -- this file is part of jdai (https://github.com/NeuroJSON/jdai)

    here = fileparts(mfilename('fullpath'));
    crate = fullfile(here, '..');          % crates/jdai-matlab
    root = fullfile(crate, '..', '..');    % the jdai-rs repository root

    % the Rust toolchain: the cargo on PATH when it can build, else TOOLCHAIN_HOME
    th = getenv('TOOLCHAIN_HOME');
    if ~isempty(th) && exist(fullfile(th, 'cargo-home', 'bin', 'cargo'), 'file')
        if ispc
            pathsep = ';';
        else
            pathsep = ':';
        end
        setenv('RUSTUP_HOME', fullfile(th, 'rustup'));
        setenv('CARGO_HOME', fullfile(th, 'cargo-home'));
        setenv('PATH', [fullfile(th, 'cargo-home', 'bin') pathsep getenv('PATH')]);
    end

    fprintf('make_jdai: building the jdai-matlab Rust static library\n');
    [status, out] = system(sprintf('cargo build --release -p jdai-matlab --manifest-path "%s"', fullfile(root, 'Cargo.toml')));
    if status ~= 0
        error('make_jdai: cargo build failed:\n%s', out);
    end

    % the static library and the system libraries a Rust static library needs here
    % (the same set the C interface links: lzma for .lzma/.lzip, then pthread/dl/m)
    if ispc
        lib = fullfile(root, 'target', 'release', 'jdai_matlab.lib');
        syslibs = {};
    elseif ismac
        lib = fullfile(root, 'target', 'release', 'libjdai_matlab.a');
        syslibs = {'-lm'};
    else
        lib = fullfile(root, 'target', 'release', 'libjdai_matlab.a');
        syslibs = {'-llzma', '-lpthread', '-ldl', '-lm'};
    end
    if ~exist(lib, 'file')
        error('make_jdai: %s not found; did the cargo build succeed?', lib);
    end

    src = fullfile(crate, 'shim', 'jdai_mex.c');
    old = cd(here);
    restore = onCleanup(@() cd(old));

    if exist('OCTAVE_VERSION', 'builtin')
        args = {'--mex', '-O2', '-o', 'jdai_mex.mex', src, lib, syslibs{:}};
        mkoctfile(args{:});
    else
        args = {'-O', ['-output' filesep 'jdai_mex'], src, lib, syslibs{:}};
        mex(args{:});
    end

    fprintf('jdai built: %s\n', which('jdai_mex'));
end