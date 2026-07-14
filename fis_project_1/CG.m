function [x, resvec, Aerrvec] = CG(A, b, x0, x_true, tol)
   
    %n = length(b);
    n = 100000;
    x = x0;
    r = b - A * x;
    p = r;
    resvec = norm(r);
    Aerrvec = sqrt((x - x_true)' * A * (x - x_true));

    for k = 1:n
        Ap = A * p;
        alpha = (r' * r) / (p' * Ap);
        x = x + alpha * p;
        r_new = r - alpha * Ap;

        resvec(end+1) = norm(r_new);
        Aerrvec(end+1) = sqrt((x - x_true)' * A * (x - x_true));

        if norm(r_new) < tol
            break;
        end

        beta = (r_new' * r_new) / (r' * r);
        p = r_new + beta * p;
        r = r_new;
    end
end
