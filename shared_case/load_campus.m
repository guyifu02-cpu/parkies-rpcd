function [p,da,id] = load_campus()
% Both chapters use the same input files. Rows are interval starts.
root = fileparts(mfilename('fullpath'));
p = jsondecode(fileread(fullfile(root, 'campus.json')));
da = readtable(fullfile(root, 'da24.csv'));
id = readtable(fullfile(root, 'id96.csv'));
assert(isequal(da.hour,(0:23)') && isequal(id.hour,(0:95)'/4));
assert(isequal(da.Properties.VariableNames,id.Properties.VariableNames));
for j = 2:width(id)
    assert(max(abs(mean(reshape(id{:,j},4,24),1)' - da{:,j})) < 1e-5);
end
assert(max(abs(id.gross_kW-id.fixed_kW-sum(id{:,12:end},2))) < 1e-5);
end
