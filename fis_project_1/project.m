%% GMRES Method

gmres_matrix_msr_1 = load_msr_matrix('gmres_matrix_msr_1.txt');

% Prescribed solution
x_gmres_1 = ones(size(gmres_matrix_msr_1,1),1);
b = gmres_matrix_msr_1 * x_gmres_1;

x0 = zeros(size(b)); % Initial guess

tol = 1e-8; % Convergence tolerance
m = 600;

% GMRES (Full, no preconditioning)
precond_type = 'none';
tic;
[x, relres, iter_count, resvec, V] = GMRES(gmres_matrix_msr_1, b, x0, tol, m, precond_type);
t = toc

figure;
semilogy(0:length(resvec)-1, resvec / resvec(1), 'b.-');
xlabel('Iteration');
ylabel('Relative Residual');
title('Full GMRES (no preconditioning)');
grid on;

% GMRES (Full, jakobi preconditioning)
precond_type = 'jacobi';
tic;
[x, relres, iter_count, resvec, V] = GMRES(gmres_matrix_msr_1, b, x0, tol, m, precond_type);
t = toc

figure;
semilogy(0:length(resvec)-1, resvec / resvec(1), 'b.-');
xlabel('Iteration');
ylabel('Relative Residual');
title('Full GMRES (jacobi preconditioning)');
grid on;

% GMRES (Full, gauss-seidel preconditioning)
precond_type = 'gauss-seidel';
tic;
[x, relres, iter_count, resvec, V] = GMRES(gmres_matrix_msr_1, b, x0, tol, m, precond_type);
t = toc

figure;
semilogy(0:length(resvec)-1, resvec / resvec(1), 'b.-');
xlabel('Iteration');
ylabel('Relative Residual');
title('Full GMRES (gauss-seidel preconditioning)');
grid on;

% GMRES (Full, ilu preconditioning)
precond_type = 'ilu';
tic;
[x, relres, iter_count, resvec, V] = GMRES(gmres_matrix_msr_1, b, x0, tol, m, precond_type);
t = toc

figure;
semilogy(0:length(resvec)-1, resvec / resvec(1), 'b.-');
xlabel('Iteration');
ylabel('Relative Residual');
title('Full GMRES (ilu preconditioning)');
grid on;

% The number of Krylov vectors = number of iterations performed = number of columns 
% in V used = dimension of the Krylov subspace built before convergence.

%% Restarted GMRES(m) with different restart values (no preconditioning)

restart_values = [10, 50, 200, 600]; % including full GMRES at the end

for i = 1:length(restart_values)
    m = restart_values(i);
    
    tic;
    [x, relres, iter_count, resvec, ~] = GMRES(gmres_matrix_msr_1, b, x0, tol, m, 'none');
    t = toc;
    
    figure;
    semilogy(0:length(resvec)-1, resvec / resvec(1), 'b.-');
    xlabel('Iteration');
    ylabel('Relative Residual');
    title(sprintf('GMRES(m = %d) — Time: %.2f s — Iterations: %d', m, t, iter_count));
    grid on;
end

%% Orthogonality check of the Krylov vectors (full GMRES)

m = 600;
[x, relres, iter_count, resvec, V] = GMRES(gmres_matrix_msr_1, b, x0, tol, m, 'none');

% Compute inner products of v1 with each vk
v1 = V(:,1);
orth_vals = zeros(1, size(V,2));
for k = 1:size(V,2)
    orth_vals(k) = abs(v1' * V(:,k));
end

figure;
semilogy(2:length(orth_vals), orth_vals(2:end), 'b.-'); % skip the 1st value as it's always 1
xlabel('k');
ylabel('|v_1^T v_k|');
title('Orthogonality of Krylov Vectors in Full GMRES (k ≥ 2)');
grid on;

%% Conjugate Gradients (CG) Method

cg_matrix_msr_1 = load_msr_matrix('cg_matrix_msr_1.txt');
cg_matrix_msr_2 = load_msr_matrix('cg_matrix_msr_2.txt');

% Prescribed solution and RHS
x_cg_1 = ones(size(cg_matrix_msr_1,1),1);
x_cg_2 = ones(size(cg_matrix_msr_2,1),1);
b1 = cg_matrix_msr_1 * x_cg_1;
b2 = cg_matrix_msr_2 * x_cg_2;

x0_1 = zeros(size(b1));  % Initial guess 1
x0_2 = zeros(size(b2));  % Initial guess 2
tol = 1e-8;

[x1, resvec1, Aerrvec1] = CG(cg_matrix_msr_1, b1, x0_1, x_cg_1, tol);
[x2, resvec2, Aerrvec2] = CG(cg_matrix_msr_2, b2, x0_2, x_cg_2, tol);

% Plot for cg_matrix_msr_1
figure;
semilogy(0:length(resvec1)-1, resvec1, 'b.-', 'DisplayName', '||r_k||_2');
hold on;
semilogy(0:length(Aerrvec1)-1, Aerrvec1, 'r.-', 'DisplayName', '||e_k||_A');
xlabel('Iteration');
ylabel('Norm');
title('CG Convergence (Matrix 1)');
legend show;
grid on;

% Plot for cg_matrix_msr_2
figure;
semilogy(0:length(resvec2)-1, resvec2, 'b.-', 'DisplayName', '||r_k||_2');
hold on;
semilogy(0:length(Aerrvec2)-1, Aerrvec2, 'r.-', 'DisplayName', '||e_k||_A');
xlabel('Iteration');
ylabel('Norm');
title('CG Convergence (Matrix 2)');
legend show;
grid on;