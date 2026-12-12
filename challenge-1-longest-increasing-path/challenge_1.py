# -*- coding: utf-8 -*-
"""
Created on Mon Aug 24 13:25:23 2026

@author: xrist
"""
import random


def longest_increasing_path(matrix):
    if not matrix or not matrix[0]:
        return 0

    m = len(matrix)
    n = len(matrix[0])

    memo = [[0]*n for _ in range(m)]
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    def dfs(r, c):

        if memo[r][c] != 0:
            return memo[r][c]

        max_path = 1
        for dr, dc in directions:
            nr = r + dr
            nc = c + dc

            if 0 <= nr < m and 0 <= nc < n and matrix[nr][nc] > matrix[r][c]:
                max_path = max(max_path, 1 + dfs(nr, nc))

        memo[r][c] = max_path
        return max_path

    global_max = 0
    for i in range(n):
        for j in range(m):
            global_max = max(global_max, dfs(i, j))

    return global_max


def generate_embedded_matrix(m, n, k):

    if k > m*n:
        raise ValueError(
            "Path length k cannot exceed the total number of matrix cells.")

    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    while True:

        path = []
        r, c = random.randint(0, m-1), random.randint(0, n-1)
        path.append((r, c))

        for _ in range(k-1):

            random.shuffle(directions)
            found_next = False
            for dr, dc in directions:

                nr, nc = r+dr, c + dc

                if 0 <= nr < m and 0 <= nc < n and (nr, nc) not in path:
                    path.append((nr, nc))
                    r, c = nr, nc
                    found_next = True
                    break

            if not found_next:
                break

        if len(path) == k:
            break

    matrix = [[k for _ in range(n)]for _ in range(m)]

    for i, (pr, pc) in enumerate(path):
        matrix[pr][pc] = i + 1

    return matrix, path


if __name__ == "__main__":
    # --- Test 1: Spiral Matrix from Assignment ---
    print("--- Test 1: Spiral Matrix ---")

    spiral_matrix = [
        [21, 22, 23, 24, 25],
        [20,  7,  8,  9, 10],
        [19,  6,  1,  2, 11],
        [18,  5,  4,  3, 12],
        [17, 16, 15, 14, 13]
    ]

    spiral_result = longest_increasing_path(spiral_matrix)
    print(f"Longest increasing path length (Expected: 25): {spiral_result}\n")

    # --- Test 2: Randomly Generated Matrix with Embedded Path ---
    print("--- Test 2: Generated Matrix ---")
    M_ROWS, N_COLS = 6, 6
    TARGET_LENGTH = 15

    generated_matrix, secret_path = generate_embedded_matrix(
        M_ROWS, N_COLS, TARGET_LENGTH)

    print(
        f"Generated a {M_ROWS}x{N_COLS} matrix with a hidden path of length {TARGET_LENGTH}:")
    for row in generated_matrix:
        print([f"{val:3}" for val in row])

    generated_result = longest_increasing_path(generated_matrix)
    print(f"\nSolver found longest path length: {generated_result}")
    assert generated_result == TARGET_LENGTH, "Solver failed to find the embedded path!"
