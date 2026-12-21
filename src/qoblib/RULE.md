# Representation selection rule (frozen on 2026-12-20, before the out-of-sample validation)

Input: the list of constraints of the problem and the type of solver/hardware. Output: a representation and a penalty weight.

1. Classify each constraint:
   - S (separable): one value per group of variables, no coupling between groups (one-hot per variable).
   - P (coupled permutation/assignment): two families of one-hot groups that intersect.
   - L (pairwise local): x_i x_j = 0.
   - K (capacity/knapsack): sum w x <= C; relative slack h = 1 - demand/capacity.
   - E (linear system of equalities): Ax = b.
2. Representation:
   - S only -> compact penalty-free code (surjective).
   - P -> native permutation representation (constraint-preserving mixer or moves). Compact code (Lehmer) only if n <= 5.
   - L -> if the solver supports constraint-preserving moves: native; if it only accepts a QUBO: penalty.
   - K -> hard constraint if the solver supports it; otherwise a decoder for the P part and a penalty for K.
   - E with m <= 4 -> LLL lattice.
3. Penalty weight:
   - If the exact threshold A* is known (Theorem 1; e.g. unweighted independent set, A* = 1): A = 1.2 A*.
   - Otherwise: two short pilots (5% of the budget): f0 = best cost with A = 0 and its violation g0; f1 = cost of a
     feasible solution. Estimate A_hat = (f1 - f0) / g0 (a lower bound on A*). Weight: A = 2 A_hat.

Predictions to validate: (a) native >= QUBO for L; (b) A = 1.2 A* is the best QUBO weight or within 10 points of it;
(c) for K, the rule's weight is within 10 points of feasibility of the best fixed weight chosen in hindsight.

## Validation result (2026-12-20)
- (a) and (b) hold on 13/13 new independent set graphs.
- (c) FAILS: the estimate A_hat = (f1 - f0)/g0 gave lam ~1-2 on routing instances 28-55 (0% feasible).
- Post-hoc revision (v2): pilot-based 'escalation' (lam = 1, 3, 9, ... until a pilot is feasible; then lam = 3x). Validated on
  20 newly generated routing instances: mean regret 4-5 points, within 10 points in 37/40 cases.
