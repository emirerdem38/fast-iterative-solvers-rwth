%% Step 1

A = load_msr_matrix('project2_spd_matrix.txt');
n = size(A,1);
x0 = ones(n,1) / sqrt(n);
tol = 1e-8;
max_iter = 10000;
[lambda_max, diffs, times] = power_iteration(A, x0, tol, max_iter);

% Plot convergence differences
figure;
semilogy(1:length(diffs), diffs, 'LineWidth',2);
xlabel('Iteration index k');
ylabel('|\lambda^{(k)} - \lambda^{(k-1)}|');
title('Power Iteration Convergence');
grid on;

%% Step 2

A1 = load_msr_matrix('project_1_matrices/cg_matrix_msr_1.txt');
A2 = load_msr_matrix('project_1_matrices/cg_matrix_msr_2.txt');

n1 = size(A1,1);
n2 = size(A2,1);

x1 = ones(n1,1) / sqrt(n1);
x2 = ones(n2,1) / sqrt(n2);

tol = 1e-8;
max_iter = 10000;

% True eigenvalues
lambda_true1 = 1.59710384442648e+08;
lambda_true2 = 4.36322641800025e+08;

% pure power iteration
[lambda1, diffs1, times1, errors1] = power_iteration(A1, x1, tol, max_iter, lambda_true1);
[lambda2, diffs2, times2, errors2] = power_iteration(A2, x2, tol, max_iter, lambda_true2);

% ----- cg_matrix_msr_1: error vs iteration -----
figure;
semilogy(1:length(errors1), errors1, 'LineWidth', 2);
xlabel('Iteration index');
ylabel('$|\lambda^{(k)} - \lambda_{\mathrm{true}}|$', 'Interpreter', 'latex');
title('True Error vs Iteration: cg\_matrix\_msr\_1');
grid on;

% ----- cg_matrix_msr_1: error vs runtime -----
figure;
semilogy(times1, errors1, 'LineWidth', 2);
xlabel('Runtime (seconds)');
ylabel('$|\lambda^{(k)} - \lambda_{\mathrm{true}}|$', 'Interpreter', 'latex');
title('True Error vs Runtime: cg\_matrix\_msr\_1');
grid on;

% ----- cg_matrix_msr_2: error vs iteration -----
figure;
semilogy(1:length(errors2), errors2, 'LineWidth', 2);
xlabel('Iteration index');
ylabel('$|\lambda^{(k)} - \lambda_{\mathrm{true}}|$', 'Interpreter', 'latex');
title('True Error vs Iteration: cg\_matrix\_msr\_2');
grid on;

% ----- cg_matrix_msr_2: error vs runtime -----
figure;
semilogy(times2, errors2, 'LineWidth', 2);
xlabel('Runtime (seconds)');
ylabel('$|\lambda^{(k)} - \lambda_{\mathrm{true}}|$', 'Interpreter', 'latex');
title('True Error vs Runtime: cg\_matrix\_msr\_2');
grid on;

m_values = [30, 50, 75, 100];
matrices = {'project_1_matrices/cg_matrix_msr_1.txt', ... 
    'project_1_matrices/cg_matrix_msr_2.txt'};
num_m = length(m_values);
num_matrices = length(matrices);

lambda_lanczos = zeros(num_m, num_matrices);
runtime_lanczos = zeros(num_m, num_matrices);
errors_lanczos = cell(num_m, num_matrices);

for mat_idx = 1:num_matrices
    matrix_name = matrices{mat_idx};
    fprintf('\nRunning Lanczos method on %s\n', matrix_name);
    for i = 1:num_m
        m = m_values(i);
        fprintf('  m = %d\n', m);
        [lambda_max, T, runtime, errors] = lanczos_method(matrix_name, m);
        lambda_lanczos(i, mat_idx) = lambda_max;
        runtime_lanczos(i, mat_idx) = runtime;
        errors_lanczos{i, mat_idx} = errors;
    end
end

true_lambda = [1.59710384442648e+08, 4.36322641800025e+08]; % known eigenvalues

% ----- cg_matrix_msr_1 -----
figure;
semilogy(times1, errors1, 'LineWidth', 2);  % True error over runtime
hold on;

% Plot final error vs runtime for each Lanczos run
markers = {'ro', 'gs', 'bd', 'k^'};
legend_entries = {'Power Iteration'};

for i = 1:length(m_values)
    err = abs(lambda_lanczos(i,1) - true_lambda(1));  % Final error for m
    t = runtime_lanczos(i,1);                         % Runtime for m
    semilogy(t, err, markers{i}, 'MarkerSize', 8, 'LineWidth', 2);
    legend_entries{end+1} = sprintf('Lanczos m = %d', m_values(i));
end

xlabel('Runtime (seconds)');
ylabel('$|\lambda^{(k)} - \lambda_{\mathrm{true}}|$', 'Interpreter', 'latex');
legend(legend_entries, 'Location', 'best');
title('Error vs Runtime: cg\_matrix\_msr\_1');
grid on;

% ----- cg_matrix_msr_2 -----
figure;
semilogy(times2, errors2, 'LineWidth', 2);  % True error over runtime
hold on;

legend_entries = {'Power Iteration'};

for i = 1:length(m_values)
    err = abs(lambda_lanczos(i,2) - true_lambda(2));  % Final error for m
    t = runtime_lanczos(i,2);                         % Runtime for m
    semilogy(t, err, markers{i}, 'MarkerSize', 8, 'LineWidth', 2);
    legend_entries{end+1} = sprintf('Lanczos m = %d', m_values(i));
end

xlabel('Runtime (seconds)');
ylabel('$|\lambda^{(k)} - \lambda_{\mathrm{true}}|$', 'Interpreter', 'latex');
legend(legend_entries, 'Location', 'best');
title('Error vs Runtime: cg\_matrix\_msr\_2');
grid on;
