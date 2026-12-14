classdef jdai
    % jdai: the compiled backend of jsonlab (from the jdai library), for MATLAB and GNU Octave
    %
    % jsonlab's loadbj, loadjson, loadyaml, loadmsgpack, savebj, savejson, saveyaml and savemsgpack
    % use it by themselves when it is on the path (their 'Backend' option: 'auto', the default; 'mex'
    % requires it; 'm' never uses it). Its methods can also be called directly:
    %
    %   [data, needdecode] = jdai.loadbj(input, opt)          % BJData (input: a file name, or the bytes)
    %   [data, needdecode] = jdai.loadubjson(input, opt)      % UBJSON
    %   [data, needdecode] = jdai.loadjson(input, opt)        % JSON (a file name, or the text)
    %   [data, needdecode] = jdai.loadyaml(input, opt)        % YAML (a file name, or the text; experimental)
    %   [data, needdecode] = jdai.loadmsgpack(input, opt)     % MessagePack (a file name, or the bytes)
    %   [data, needdecode, mmap] = jdai.loadbj(input, opt)    % also the JSON-Mmap table (loadjson as well);
    %                                                         % opt.MmapOnly: data is the table
    %   bytes = jdai.savebj(rootname, obj, opt)               % BJData; opt.FileName writes a file
    %   text  = jdai.savejson(rootname, obj, opt)             % JSON
    %   text  = jdai.saveyaml(rootname, obj, opt)             % YAML
    %   bytes = jdai.savemsgpack(rootname, obj, opt)          % MessagePack; opt.PackedArray: typed N-D arrays
    %   ver   = jdai.version()
    %   n     = jdai.threads()  /  jdai.threads(n)            % threads for compression and decoding
    %   tf    = jdai.available()                              % whether the MEX file is built
    %   z     = jdai.zip(x, method[, level])                 % the bytes of x compressed ('zlib', 'gzip', 'zstd', ...),
    %                                                         % a uint8 row; level 0 or none: the method's default
    %   bytes = jdai.unzip(z, method)                         % decompressed, a uint8 row (used by jsonlab's
    %                                                         % zlibencode/zlibdecode/gzipencode/gzipdecode)
    %
    % opt is a struct of jsonlab's options for the matching .m function, or name/value pairs (names
    % are case-insensitive): jdai.loadbj('scan.bjd', 'SimplifyCell', 1). The results are the ones the
    % .m functions give. needdecode is true when annotations that jdai leaves to jsonlab (maps, tables,
    % graphs, ...) remain: run jdatadecode on data then. An option or value jdai does not handle
    % raises the error 'jdai:unsupported', and jsonlab uses its .m code instead.
    %
    % The methods call the MEX file jdai_mex. Build it with make_jdai (in this folder), after building
    % the jdai library with CMake.
    %
    % -- this file is part of jdai (https://github.com/NeuroJSON/jdai)

    methods (Static)

        function varargout = loadbj(input, varargin)
            [varargout{1:max(nargout, 1)}] = jdai_mex('loadbj', input, jdai.options(varargin));
        end

        function varargout = loadubjson(input, varargin)
            [varargout{1:max(nargout, 1)}] = jdai_mex('loadubjson', input, jdai.options(varargin));
        end

        function varargout = loadjson(input, varargin)
            [varargout{1:max(nargout, 1)}] = jdai_mex('loadjson', input, jdai.options(varargin));
        end

        function varargout = loadyaml(input, varargin)
            [varargout{1:max(nargout, 1)}] = jdai_mex('loadyaml', input, jdai.options(varargin));
        end

        function varargout = loadmsgpack(input, varargin)
            [varargout{1:max(nargout, 1)}] = jdai_mex('loadmsgpack', input, jdai.options(varargin));
        end

        function varargout = savemsgpack(rootname, obj, varargin)
            opt = jdai.options(varargin);
            [varargout{1:jdai.saveouts(nargout, opt)}] = jdai_mex('savemsgpack', rootname, obj, opt);
        end

        function varargout = savebj(rootname, obj, varargin)
            opt = jdai.options(varargin);
            [varargout{1:jdai.saveouts(nargout, opt)}] = jdai_mex('savebj', rootname, obj, opt);
        end

        function varargout = savejson(rootname, obj, varargin)
            opt = jdai.options(varargin);
            [varargout{1:jdai.saveouts(nargout, opt)}] = jdai_mex('savejson', rootname, obj, opt);
        end

        function varargout = saveyaml(rootname, obj, varargin)
            opt = jdai.options(varargin);
            [varargout{1:jdai.saveouts(nargout, opt)}] = jdai_mex('saveyaml', rootname, obj, opt);
        end

        function ver = version()
            ver = jdai_mex('version');
        end

        function n = threads(varargin)
            n = jdai_mex('threads', varargin{:});
        end

        function z = zip(x, method, level)
            if nargin < 3
                level = 0;
            end
            z = jdai_mex('zip', x, method, level);
        end

        function bytes = unzip(z, method)
            bytes = jdai_mex('unzip', z, method);
        end

        function tf = available()
            tf = exist('jdai_mex', 'file') == 3;
        end

    end

    methods (Static, Access = private)

        function opt = options(args)
            % a struct of options, from one struct or name/value pairs
            if isempty(args)
                opt = struct();
            elseif length(args) == 1 && isstruct(args{1})
                opt = args{1};
            elseif mod(length(args), 2) == 0 && all(cellfun(@ischar, args(1:2:end)))
                opt = struct();
                for k = 1:2:length(args)
                    opt.(args{k}) = args{k + 1};
                end
            else
                error('jdai:usage', 'jdai: options are a struct or name/value pairs');
            end
        end

        function n = saveouts(n, opt)
            % a save without an output argument still gives the text or bytes when no file is named
            if n == 0
                k = find(strcmpi(fieldnames(opt), 'FileName'), 1);
                fn = fieldnames(opt);
                n = double(isempty(k) || isempty(opt.(fn{k})));
            end
        end

    end
end
