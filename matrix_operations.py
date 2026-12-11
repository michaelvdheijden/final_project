"""Small matrix toolkit written by hand.

A matrix is a list of rows, and each row is a list of numbers.
A vector is a plain list of numbers.
"""

import math


def number_of_rows(matrix):
    return len(matrix)


def number_of_columns(matrix):
    return len(matrix[0])


def zero_matrix(rows, columns):
    return [[0.0 for _ in range(columns)] for _ in range(rows)]


def identity_matrix(size):
    identity = zero_matrix(size, size)
    for index in range(size):
        identity[index][index] = 1.0
    return identity


def transpose(matrix):
    rows, columns = number_of_rows(matrix), number_of_columns(matrix)
    transposed = zero_matrix(columns, rows)
    for row in range(rows):
        for column in range(columns):
            transposed[column][row] = matrix[row][column]
    return transposed


def matrix_multiply(left, right):
    if number_of_columns(left) != number_of_rows(right):
        raise ValueError("Inner dimensions do not match.")
    rows, inner, columns = number_of_rows(left), number_of_rows(right), number_of_columns(right)
    product = zero_matrix(rows, columns)
    for row in range(rows):
        for column in range(columns):
            running_sum = 0.0
            for k in range(inner):
                running_sum += left[row][k] * right[k][column]
            product[row][column] = running_sum
    return product


def matrix_vector_multiply(matrix, vector):
    result = []
    for row in matrix:
        running_sum = 0.0
        for entry, element in zip(row, vector):
            running_sum += entry * element
        result.append(running_sum)
    return result


def scale_matrix(matrix, factor):
    return [[factor * entry for entry in row] for row in matrix]


def leading_block(matrix, size):
    """Top-left size x size corner of a square matrix."""
    return [row[:size] for row in matrix[:size]]


def invert_matrix(matrix):
    """Inverse by Gauss-Jordan elimination with partial pivoting.

    We write [A | I] next to each other and use row operations until the left
    half becomes I; the right half is then the inverse of A.
    """
    size = number_of_rows(matrix)
    identity = identity_matrix(size)
    augmented = [list(matrix[row]) + identity[row] for row in range(size)]

    for pivot_column in range(size):
        pivot_row = pivot_column
        for candidate_row in range(pivot_column + 1, size):
            if abs(augmented[candidate_row][pivot_column]) > abs(augmented[pivot_row][pivot_column]):
                pivot_row = candidate_row
        if abs(augmented[pivot_row][pivot_column]) < 1e-14:
            raise ValueError("Matrix is singular (or very close to it) and cannot be inverted.")
        augmented[pivot_column], augmented[pivot_row] = augmented[pivot_row], augmented[pivot_column]

        pivot_value = augmented[pivot_column][pivot_column]
        augmented[pivot_column] = [entry / pivot_value for entry in augmented[pivot_column]]

        for other_row in range(size):
            if other_row == pivot_column:
                continue
            factor = augmented[other_row][pivot_column]
            if factor != 0.0:
                augmented[other_row] = [
                    other_entry - factor * pivot_entry
                    for other_entry, pivot_entry in zip(augmented[other_row], augmented[pivot_column])
                ]

    return [row[size:] for row in augmented]


def determinant(matrix):
    """Determinant by Gaussian elimination: the product of the pivots, with a sign flip per row swap."""
    size = number_of_rows(matrix)
    working_copy = [list(row) for row in matrix]
    result = 1.0
    for pivot_column in range(size):
        pivot_row = pivot_column
        for candidate_row in range(pivot_column + 1, size):
            if abs(working_copy[candidate_row][pivot_column]) > abs(working_copy[pivot_row][pivot_column]):
                pivot_row = candidate_row
        if working_copy[pivot_row][pivot_column] == 0.0:
            return 0.0
        if pivot_row != pivot_column:
            working_copy[pivot_column], working_copy[pivot_row] = working_copy[pivot_row], working_copy[pivot_column]
            result = -result
        pivot_value = working_copy[pivot_column][pivot_column]
        result *= pivot_value
        for lower_row in range(pivot_column + 1, size):
            factor = working_copy[lower_row][pivot_column] / pivot_value
            for column in range(pivot_column, size):
                working_copy[lower_row][column] -= factor * working_copy[pivot_column][column]
    return result


def eigenvalues_of_2x2(matrix):
    """Both eigenvalues of a 2x2 matrix, largest first.

    They solve lambda^2 - trace * lambda + determinant = 0. In the Johansen test
    the matrix is similar to a symmetric one, so the eigenvalues are real.
    """
    trace = matrix[0][0] + matrix[1][1]
    det = matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
    discriminant = (trace / 2.0) ** 2 - det
    if discriminant < 0:
        if discriminant > -1e-12:
            discriminant = 0.0
        else:
            raise ValueError("This 2x2 matrix has complex eigenvalues.")
    half_trace = trace / 2.0
    root = math.sqrt(discriminant)
    return [half_trace + root, half_trace - root]


def eigenvector_of_2x2(matrix, eigenvalue):
    """A (not normalised) vector v with matrix * v = eigenvalue * v.

    The rows of (matrix - eigenvalue * I) are both orthogonal to v, so v can be
    read off from whichever row is larger (for numerical safety).
    """
    a = matrix[0][0] - eigenvalue
    b = matrix[0][1]
    c = matrix[1][0]
    d = matrix[1][1] - eigenvalue
    if abs(a) + abs(b) >= abs(c) + abs(d):
        return [-b, a] if (a != 0.0 or b != 0.0) else [1.0, 0.0]
    return [-d, c]
