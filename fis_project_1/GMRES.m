function [x, relres, iter_count, resvec, V] = GMRES(A, b, x0, tol, m, precond_type)
    n = length(b);
    x = x0;
    resvec = [];
    iter_count = 0;

    % Build preconditioner M such that M \approx A^-1
    switch lower(precond_type)
        case 'none'
            applyM = @(v) v;
        case 'jacobi'
            D = diag(A);
            applyM = @(v) v ./ D;
        case 'gauss-seidel'
            L = tril(A);
            applyM = @(v) L \ v;
        case 'ilu'
            setup.type = 'nofill';
            [L, U] = ilu(sparse(A), setup);
            applyM = @(v) U \ (L \ v);
        otherwise
            error('Unknown preconditioner type: %s', precond_type);
    end

    % Initial residual and preconditioning
    r = applyM(b - A*x);
    beta = norm(r);
    resvec = beta;
    relres = beta / norm(applyM(b));

    max_restarts = 600;
    outer_iter = 0;

    while relres > tol && outer_iter < max_restarts
        V = zeros(n, m+1);
        H = zeros(m+1, m);
        cs = zeros(m, 1);  % cosines
        sn = zeros(m, 1);  % sines

        V(:,1) = r / beta;
        g = zeros(m+1, 1);
        g(1) = beta;

        for j = 1:m
            w = applyM(A * V(:,j));

            % Gram-Schmidt orthogonalization
            for i = 1:j
                H(i,j) = V(:,i)' * w;
                w = w - H(i,j) * V(:,i);
            end
            H(j+1,j) = norm(w);
            if H(j+1,j) ~= 0
                V(:,j+1) = w / H(j+1,j);
            else
                break;
            end

            % previous Givens rotations
            for k = 1:j-1
                temp = cs(k)*H(k,j) + sn(k)*H(k+1,j);
                H(k+1,j) = -sn(k)*H(k,j) + cs(k)*H(k+1,j);
                H(k,j) = temp;
            end

            % Givens rotation
            d = sqrt(H(j,j)^2 + H(j+1,j)^2);
            cs(j) = H(j,j) / d;
            sn(j) = H(j+1,j) / d;
            H(j,j) = d;
            H(j+1,j) = 0;

            % Apply to g
            temp = cs(j)*g(j) + sn(j)*g(j+1);
            g(j+1) = -sn(j)*g(j) + cs(j)*g(j+1);
            g(j) = temp;

            relres = abs(g(j+1)) / norm(applyM(b));
            resvec(end+1) = abs(g(j+1));
            if relres < tol
                break;
            end
        end

        V = V(:,1:j); % Return only the Krylov vectors actually used

        % Solve R y = g
        y = H(1:j,1:j) \ g(1:j);
        x = x + V(:,1:j) * y;

        % Update residual for next restart
        r = applyM(b - A*x);
        beta = norm(r);
        relres = beta / norm(applyM(b));
        resvec(end+1) = beta;
        iter_count = iter_count + j;
        outer_iter = outer_iter + 1;
    end
end