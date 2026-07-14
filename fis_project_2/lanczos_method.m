function [lambda_max, T, runtime, errors] = lanczos_method(filename, m)

    switch filename
        case 'project_1_matrices/cg_matrix_msr_1.txt'
            lambda_true = 1.59710384442648e+08;
        case 'project_1_matrices/cg_matrix_msr_2.txt'
            lambda_true = 4.36322641800025e+08;
    end

    A = load_msr_matrix(filename);
    n = size(A,1);
    
    x = ones(n,1) / sqrt(n); % initial guess

    Q = zeros(n,m); % orthonormal basis
    alpha = zeros(m,1); % diagonal of T
    beta = zeros(m-1,1); % off-diagonal of T

    q = x / norm(x); % normalize
    Q(:,1) = q;

    tic;
    for j = 1:m
        w = A * Q(:,j);

        if j > 1
            w = w - beta(j-1) * Q(:,j-1);
        end

        alpha(j) = Q(:,j)' * w;
        w = w - alpha(j) * Q(:,j);

        if j < m
            beta(j) = norm(w);
            
            if beta(j) == 0 % terminate krylov earlyy
                m = j;
                alpha = alpha(1:m);
                beta = beta(1:m-1);
                Q = Q(:,1:m);
                break;
            end

            Q(:,j+1) = w / beta(j);
        end
    end
    runtime = toc;

    T = diag(alpha) + diag(beta,1) + diag(beta,-1); % tridiagonal matrix T

    % tol
    if m == 30
        tol = 1e-2;
    elseif m == 50
        tol = 1e-4;
    elseif m == 75
        tol = 1e-6;
    elseif m == 100
        tol = 1e-10;
    end

    y0 = ones(m,1) / sqrt(m); % initial guess

    [lambda_max, ~, ~, errors] = power_iteration(T, y0, tol, 1000, lambda_true);

    fprintf('Lanczos (m=%d) converged with eigenvalue %.4f.\n', m, lambda_max);
    fprintf('Runtime excluding power iteration: %.4f seconds\n', runtime);
end
