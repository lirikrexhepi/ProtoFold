# Experimental Evaluation & Complexity Analysis

## 1. Theoretical Time & Space Complexity

| Algorithm | Time Complexity | Space Complexity | Guarantees | Search-Space Reduction |
|---|---|---|---|---|
| Branch & Bound (Exact) | O(b^N) worst-case, heavily pruned | O(N) recursion stack | Exact global optimum (small N) | Symmetry breaking + parity lower bound + dead-end exit check |
| A* Search | O(b^N) worst-case, guided by f=g+h | O(M) open/closed sets | Optimal when heuristic is admissible | Canonical duplicate hashing + dead-end check |
| Beam Search (Classical / AI) | O(N * K * b) | O(K * N) | Fast heuristic (K = beam width) | Beam width K pruning + canonical duplicate hashing + ML lookahead |
| Simulated Annealing | O(T * N) (T = iterations) | O(N) | Anytime global-escape heuristic | Valid-move neighborhood (Pivot, Corner, Crankshaft, Pull) |
| Genetic Algorithm | O(G * P * N) | O(P * N) | Population-based global search | Elitism + collision-repair crossover |
| Hybrid (GA + AI Beam + SA) | O((G*P + N*K + T) * N) | O(max(P, K) * N) | Best empirical quality on N >= 18 | Combines all reductions + multi-stage refinement |

*(Here `b` is the lattice branching factor: up to 3 in 2D and 5 in 3D, averaging ~2.65 and ~4.68 for self-avoiding walks.)*

## 2. Experimental Scaling Results (3D Lattice, 20x20 Miyazawa-Jernigan Matrix)

| N | Algorithm | Total Energy | Valid | Explored | Pruned % | Time (s) | Peak Mem (KB) |
|---:|---|---:|:---:|---:|---:|---:|---:|
| 6 | Branch & Bound | -2.96 | Yes | 242 | 90.83% | 0.009 | 6.9 |
| 6 | A* Search | -2.96 | Yes | 248 | 88.95% | 0.018 | 221.7 |
| 6 | Simulated Annealing | -2.96 | Yes | 2,101 | 6.42% | 0.053 | 3.1 |
| 6 | Genetic Algorithm | -2.96 | Yes | 7,461 | 0.00% | 0.201 | 16.3 |
| 6 | Beam (Classical) | -2.96 | Yes | 248 | 88.95% | 0.014 | 103.2 |
| 6 | Beam (AI-Guided) | -2.96 | Yes | 248 | 88.95% | 0.043 | 1196.5 |
| 6 | Hybrid (GA+Beam+SA) | -2.96 | Yes | 5,041 | 0.00% | 0.142 | 92.5 |
| 9 | Branch & Bound | -6.27 | Yes | 13,954 | 94.76% | 0.297 | 5.9 |
| 9 | A* Search | -6.18 | Yes | 3,470 | 98.49% | 0.203 | 3856.7 |
| 9 | Simulated Annealing | -6.27 | Yes | 3,151 | 98.63% | 0.091 | 5.2 |
| 9 | Genetic Algorithm | -6.27 | Yes | 7,364 | 96.80% | 0.238 | 21.1 |
| 9 | Beam (Classical) | -6.18 | Yes | 968 | 99.58% | 0.048 | 136.9 |
| 9 | Beam (AI-Guided) | -6.18 | Yes | 968 | 99.58% | 0.082 | 126.5 |
| 9 | Hybrid (GA+Beam+SA) | -6.27 | Yes | 7,593 | 96.70% | 0.292 | 125.6 |
| 12 | Branch & Bound | -13.03 | Yes | 64,550 | 99.75% | 1.400 | 6.9 |
| 12 | A* Search | -13.03 | Yes | 1,478 | 99.99% | 0.094 | 1827.6 |
| 12 | Simulated Annealing | -13.03 | Yes | 4,201 | 99.98% | 0.179 | 6.0 |
| 12 | Genetic Algorithm | -13.03 | Yes | 7,485 | 99.97% | 0.323 | 24.9 |
| 12 | Beam (Classical) | -11.83 | Yes | 1,688 | 99.99% | 0.097 | 229.1 |
| 12 | Beam (AI-Guided) | -13.03 | Yes | 1,688 | 99.99% | 0.177 | 206.6 |
| 12 | Hybrid (GA+Beam+SA) | -13.03 | Yes | 10,160 | 99.96% | 0.507 | 202.8 |
| 16 | A* Search | 1.70 | Yes | 18,044 | 99.99% | 1.413 | 31598.2 |
| 16 | Simulated Annealing | -15.33 | Yes | 5,601 | 99.99% | 0.253 | 6.5 |
| 16 | Genetic Algorithm | -17.23 | Yes | 7,407 | 99.99% | 0.361 | 28.5 |
| 16 | Beam (Classical) | -17.14 | Yes | 2,648 | 99.99% | 0.171 | 448.7 |
| 16 | Beam (AI-Guided) | -17.14 | Yes | 2,648 | 99.99% | 0.281 | 318.5 |
| 16 | Hybrid (GA+Beam+SA) | -17.14 | Yes | 13,589 | 99.99% | 0.780 | 307.4 |
| 22 | Simulated Annealing | -26.52 | Yes | 7,701 | 99.99% | 0.388 | 11.1 |
| 22 | Genetic Algorithm | -27.92 | Yes | 7,357 | 99.99% | 0.411 | 35.1 |
| 22 | Beam (Classical) | -29.20 | Yes | 4,088 | 99.99% | 0.254 | 478.8 |
| 22 | Beam (AI-Guided) | -29.54 | Yes | 4,088 | 99.99% | 0.438 | 385.0 |
| 22 | Hybrid (GA+Beam+SA) | -29.20 | Yes | 17,828 | 99.99% | 1.189 | 380.9 |
| 30 | Simulated Annealing | -37.52 | Yes | 10,501 | 99.99% | 0.668 | 14.2 |
| 30 | Genetic Algorithm | -38.71 | Yes | 7,399 | 99.99% | 0.561 | 72.0 |
| 30 | Beam (Classical) | -45.30 | Yes | 6,008 | 99.99% | 0.386 | 446.2 |
| 30 | Beam (AI-Guided) | -41.89 | Yes | 6,008 | 99.99% | 0.632 | 452.7 |
| 30 | Hybrid (GA+Beam+SA) | -45.30 | Yes | 20,210 | 99.99% | 1.379 | 441.8 |
