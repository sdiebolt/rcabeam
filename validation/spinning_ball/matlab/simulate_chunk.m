function simulate_chunk(params_file, jobs, out_dir)
% Simulate the listed transmissions (1-based job numbers) of a row-column array with Field II.
%
% Each job is one plane-wave transmission at one time: the scatterers rotate rigidly about an axis
% through the phantom center, and the row (RC) or column (CR) aperture transmits while the orthogonal
% aperture receives. Results are written one file per job, so an interrupted run can resume.
%
% Coordinates are (x, y, z) with z the depth. Rows are elongated along x and indexed by y; columns
% are elongated along y and indexed by x. A plane wave steered by theta has element delays
% pos * sin(theta) / c + offset, so its arrival time at (u, z) is (z cos(theta) + u sin(theta)) / c + offset.
% The offset keeps every delay positive and is a whole number of carrier periods, so it shifts the echoes
% in time without changing their carrier phase.

P = load(params_file);
addpath(char(P.field_ii_dir));
field_init(-1);
set_field('c', P.c);
set_field('fs', P.fs);

pos = ((0:P.n_elements - 1) - (P.n_elements - 1) / 2) * P.pitch;
length_m = P.n_elements * P.pitch;
n_sub = ceil(length_m / P.sub_length);
row_aperture = xdc_rectangles(rectangles(pos, true, P.element_width, n_sub, length_m / n_sub), ...
    [zeros(P.n_elements, 1), pos', zeros(P.n_elements, 1)], [0 0 1]);
column_aperture = xdc_rectangles(rectangles(pos, false, P.element_width, n_sub, length_m / n_sub), ...
    [pos', zeros(P.n_elements, 1), zeros(P.n_elements, 1)], [0 0 1]);

t = -2 / P.f0:1 / P.fs:2 / P.f0;
impulse = exp(-(t * P.f0 * P.impulse_width).^2) .* cos(2 * pi * P.impulse_hz * t);
excitation = sin(2 * pi * P.f0 * (0:1 / P.fs:P.excitation_cycles / P.f0));
for aperture = [row_aperture, column_aperture]
    xdc_impulse(aperture, impulse);
    xdc_excitation(aperture, excitation);
end

if ~exist(out_dir, 'dir'), mkdir(out_dir); end
axis_unit = P.axis(:)' / norm(P.axis);
for job = jobs(:)'
    file = fullfile(out_dir, sprintf('tx_%05d.mat', job));
    if exist(file, 'file'), continue; end   % Python checks that existing files used the same parameters.
    points = P.points; amplitudes = P.amplitudes(:);
    if isfield(P, 'first')   % Jobs may cover a subset of the scatterers, so a large static phantom can be split.
        subset = P.first(job):P.last(job);
        points = points(subset, :); amplitudes = amplitudes(subset);
    end
    points = rotate(points, P.center, axis_unit, P.omega * P.times(job));
    if isfield(P, 'shifts')   % A rigid shift along z, for the displacement states of pulsating tissue.
        points(:, 3) = points(:, 3) + P.shifts(job);
    end
    delays = pos * sin(P.angles(P.angle_index(job))) / P.c + P.tx_offsets(P.angle_index(job));
    if P.config(job) == 1   % Rows transmit, columns receive.
        transmit = row_aperture; receive = column_aperture;
    else                    % Columns transmit, rows receive.
        transmit = column_aperture; receive = row_aperture;
    end
    xdc_times_focus(transmit, 0, delays);
    [v, t1] = calc_scat_multi(transmit, receive, points, amplitudes);
    v = single(v); %#ok<NASGU>
    save(file, 'v', 't1', '-v7');
end
% Field II's cleanup can hang at exit, so signal completion first; the caller then stops this process.
fid = fopen(fullfile(out_dir, sprintf('done_%05d', jobs(1))), 'w'); fclose(fid);
exit(0);
end

function rect = rectangles(pos, rows, width, n_sub, sub_length)
% Mathematical sub-elements of each physical element, as Field II rectangle rows.
n = numel(pos); rect = zeros(n * n_sub, 19); k = 0; total = n_sub * sub_length;
for e = 1:n
    for s = 1:n_sub
        k = k + 1;
        a = -total / 2 + (s - 1) * sub_length; b = a + sub_length;
        c0 = pos(e) - width / 2; c1 = pos(e) + width / 2;
        if rows
            x = [a b b a]; y = [c0 c0 c1 c1]; wx = sub_length; hy = width; cx = (a + b) / 2; cy = pos(e);
        else
            x = [c0 c1 c1 c0]; y = [a a b b]; wx = width; hy = sub_length; cx = pos(e); cy = (a + b) / 2;
        end
        rect(k, :) = [e, x(1) y(1) 0, x(2) y(2) 0, x(3) y(3) 0, x(4) y(4) 0, 1, wx, hy, cx, cy, 0];
    end
end
end

function q = rotate(p, center, axis_unit, angle)
% Rodrigues rotation of the rows of p about an axis through center.
r = p - center;
c = cos(angle); s = sin(angle);
cross_term = cross(repmat(axis_unit, size(r, 1), 1), r, 2);
q = r * c + cross_term * s + (r * axis_unit') .* axis_unit * (1 - c) + center;
end
