function [lambda_max, diffs, times, errors] = power_iteration(A, x0, tol, max_iter, lambda_true)

    x = x0 / norm(x0);
    lambda_old = 0;
    diffs = [];
    errors = [];
    times = zeros(max_iter,1);
    
    has_true = nargin == 5;  % true if lambda_true is provided
    if ~has_true
        lambda_true = NaN;   % dummy value
    end

    tic;
    for k = 1:max_iter
        y = A * x;
        lambda_new = x' * y;
        x = y / norm(y);

        diff = abs(lambda_new - lambda_old);
        diffs = [diffs; diff];
        times(k) = toc;

        if has_true
            error = abs(lambda_new - lambda_true);
            errors = [errors; error];
        end

        if diff < tol
            break;
        end

        lambda_old = lambda_new;
    end

    lambda_max = lambda_new;
    times = times(1:k);
    if has_true
        errors = errors(1:k);
    end

    fprintf('Power iteration converged in %d iterations.\n', k);
    fprintf('Approximate largest eigenvalue: %.4f\n', lambda_max);
end
