# Proposition 1 (EDF guard) — statement and proof

## Setting
One preemptive processor. Job j has release r_j, budget C_j, absolute deadline d_j and actual
processing time p_j, all integers. Safe regime: p_j <= C_j for every job. No overheads
(context-switch cost 0, decision cost 0). A decision is made at every release and completion.
EDF runs the pending job with the earliest deadline (ties: earlier release first).

At a decision time t, let A(t) be the pending jobs sorted by deadline, d_1 <= ... <= d_n, and
e_i(t) the time job i has run so far. With R_i(t) = max(C_i - e_i(t), 1), the guard holds when

    for every k:   R_1(t) + ... + R_k(t)  <=  d_k - t.                    (G)

The guarded policy runs the head of A(t) (the EDF choice) whenever (G) holds, and otherwise
the job picked by the scorer.

**Budget-feasible instance.** EDF meets every deadline when each job runs exactly C_j.

## Proposition 1
If the instance is budget-feasible, then (G) holds at every decision point of the guarded
policy. Hence the guarded policy makes exactly EDF's decisions, the scorer is never asked,
and no job misses its deadline.

## Proof
Two standard facts about preemptive EDF on one processor:
(F1) EDF is optimal: if any schedule meets all deadlines, EDF does (Dertouzos 1974).
(F2) Sustainability: if EDF meets all deadlines on an instance, it still does after any
     processing times are reduced. (The original EDF schedule, with the freed time left idle,
     is feasible for the reduced instance; apply F1.)

Induction over decision points t_1 < t_2 < ... . Suppose the guarded policy has made EDF's
decisions before t, so its state at t equals the state of EDF on the actual instance.

Build the instance I' with p'_j = p_j for jobs completed before t and p'_j = C_j for every
other job (pending at t or released later). Since p'_j <= C_j, F2 and budget-feasibility give:
EDF meets every deadline on I'.

Up to time t, EDF behaves identically on I' and on the actual instance: its choices depend only
on releases, deadlines and completions, and the completions before t are the same (a job pending
at t has e_j(t) < p_j <= C_j = p'_j, so it has not completed in I' either). So at t, EDF on I'
has the same pending set A(t), and job i still needs C_i - e_i(t) = R_i(t) units
(R_i(t) >= 1 because e_i(t) < p_i <= C_i and times are integers).

In EDF's schedule of I' from t, job k of A(t) cannot complete before jobs 1..k-1 of A(t): they
are pending from t and have earlier deadlines (or equal deadlines and earlier release). So job k
completes no earlier than t + R_1 + ... + R_k. EDF meets d_k on I', hence
t + R_1 + ... + R_k <= d_k for every k. That is exactly (G).

So the guard holds at t and the guarded policy picks the EDF head; the induction continues.
The guarded policy therefore equals EDF on the actual instance, and by F2 (p_j <= C_j) EDF meets
every deadline. QED.

## Remarks
- With overheads, the same argument holds if budget-feasibility is checked with each budget
  inflated by the worst-case overhead a job can incur.
- In the noisy regime budgets are not upper bounds, so the proposition does not apply; the
  co-processor has a configuration bit that turns the guard off there.
- Checked empirically: tests/test_core.py::test_proposition_1 runs every budget-feasible instance
  among 300 safe-regime seeds and confirms the scorer is never called and nothing is missed.
