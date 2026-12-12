% Copyright (c) 2026 Qianqian Fang. All rights reserved.
% Proprietary and confidential; see LICENSE in the repository root.
%
% Values written by mima's savebj for the cross-check with led's bjdata.pas (gen.sh).
c = {};
c{end + 1} = {'int', int8(-5)};
c{end + 1} = {'uint64', uint64(18446744073709551615)};
c{end + 1} = {'row', [1 2 3]};
c{end + 1} = {'col', [1; 2; 3]};
c{end + 1} = {'matrix', [1 2; 3 4; 5 6]};
c{end + 1} = {'nd', reshape(int16(1:24), 2, 3, 4)};
c{end + 1} = {'floats', [0.5 -1.25 1e300 pi]};
c{end + 1} = {'single', single([1.5 2.5; 3.5 4.5])};
c{end + 1} = {'special', [NaN Inf -Inf 1]};
c{end + 1} = {'logical', [true false true]};
c{end + 1} = {'complex', [1+2i 3-4i]};
c{end + 1} = {'text', 'héllo wörld'};
c{end + 1} = {'charmat', ['ab'; 'cd']};
c{end + 1} = {'cell', {1, 'two', [3 4], {5, 'six'}}};
c{end + 1} = {'struct', struct('a', 1, 'b', 'x', 'c', struct('d', [1 2]))};
c{end + 1} = {'soa_col', struct('id', {uint8(1), uint8(2), uint8(3)}, 'v', {1.5, 2.5, 3.5}, 'ok', {true, false, true})};
c{end + 1} = {'soa_row', {struct('id', {uint16(1), uint16(2)}, 'p', {[1 2 3], [4 5 6]}), 'soaformat', 'row'}};
c{end + 1} = {'soa_dict', struct('s', {'on', 'off', 'on', 'on'})};
c{end + 1} = {'soa_fixed', struct('s', {'a', 'bcd', 'ef'})};
c{end + 1} = {'soa_offset', {struct('s', {'alpha', 'b', 'gamma'}), 'SoAThreshold', 0}};
c{end + 1} = {'soa_nested', struct('pos', {struct('x', 1, 'y', 2), struct('x', 3, 'y', 4)}, 'n', {int32(7), int32(8)})};
c{end + 1} = {'soa_nd', repmat(struct('a', uint8(1), 'b', 2.5), 2, 3)};
c{end + 1} = {'map', containers.Map({'k1', 'k2'}, {1, 'v'})};
c{end + 1} = {'compressed', reshape(uint8(mod(0:999, 7)), 10, 100)};
c{end + 1} = {'empty', {[], '', {}}};
for k = 1:numel(c)
    name = c{k}{1};
    v = c{k}{2};
    if (iscell(v) && ~isempty(v) && isstruct(v{1}))
        b = savebj('', v{1}, v{2:end});
    else
        b = savebj('', v);
    end
    f = fopen([name '.bjd'], 'wb');
    fwrite(f, uint8(b));
    fclose(f);
end
