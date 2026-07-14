function A = load_msr_matrix(filename)

    fid = fopen(filename, 'r'); % Open the file

    symmetry = fgetl(fid);
    size = sscanf(fgetl(fid), '%f');
    data = fscanf(fid, '%f', [2, Inf])';

    fclose(fid);
    
    A = zeros(size(1));
    off_diagonal_elements = NaN(size(1),1);

    % Load diagonal elements
    for i = 1:size(1)
        A(i,i) = data(i,2);
        off_diagonal_elements(i) = data(i+1,1)-data(i,1);
    end
    
    % Load off-diagonal elements
    row = 1;
    off_diagonals_per_row = off_diagonal_elements(row);
    i = size(1) + 2;
    while i <= size(2)
        if off_diagonals_per_row ~= 0
            A(row,data(i,1)) = data(i,2);
            off_diagonals_per_row = off_diagonals_per_row - 1;
            i = i + 1;
        elseif off_diagonals_per_row == 0 && off_diagonal_elements(row) ~= 0
            row = row + 1;
            off_diagonals_per_row = off_diagonal_elements(row);
        else
            row = row + 1;
            off_diagonals_per_row = off_diagonal_elements(row);
        end
    end

    if symmetry == 's'
        A = A + tril(A, -1)';
    end

    fprintf('%s is loaded. Size: %d x %d. Symmetry: %s\n', filename, size(1), size(1), symmetry);
end