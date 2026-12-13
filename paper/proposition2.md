# Proposition 2 (critical jobs first) — statement and proof

## Setting
As in Proposition 1: one preemptive processor; job j has release r_j, budget C_j, absolute
deadline d_j and actual processing time p_j, all integers; no overheads; a decision is made at
every release and every completion. In addition, each job is either critical (HI) or
best-effort (LO).

**Critical-first policy.** At a decision time t, if any HI job is pending, run the pending HI job
with the earliest deadline (ties: earlier release). Otherwise run the job chosen by a *base policy*
among the pending jobs (all of them LO). The base policy can be anything; in the co-processor it is
the guarded scheduler of Proposition 1 (EDF guard + learned scorer).

**HI sub-instance.** The instance restricted to the HI jobs. It is *budget-feasible* if EDF meets
every HI deadline when each HI job runs exactly C_j.

## Proposition 2
(i) Under the critical-first policy, the HI jobs are executed exactly as EDF executes the HI
sub-instance on its own, whatever the base policy does and whatever the LO jobs are.

(ii) Hence, if the HI sub-instance is budget-feasible and every HI job keeps to its budget
(p_j <= C_j), every HI job meets its deadline, for every base policy, so for every scorer.

## Proof
Let E be the schedule that EDF produces for the HI sub-instance alone. We show that at every
time t the critical-first policy runs a HI job exactly when E does, and the same one.

Induction over the decision points t_1 < t_2 < ... of the critical-first policy. Suppose the two
schedules agree on HI executions before t. Then the HI jobs pending at t are the same in both,
with the same executed times (completions of HI jobs before t coincide).

- If no HI job is pending at t, E is idle until the next HI release, and the critical-first policy
  runs no HI job either (there is none). A HI release is a decision point of both schedules.
- If HI jobs are pending, the critical-first policy runs the earliest-deadline pending HI job, which
  is EDF's choice in E at t. Until the next decision point of the critical-first policy, nothing
  changes the pending HI set (every HI release and completion is a decision point), so both run
  the same job for the same time. Decision points caused by LO releases do not change the choice:
  the pending HI set and its deadlines are unchanged, so the same HI job keeps running.

So the HI executions coincide at all times, which is (i). For (ii): E meets every HI deadline when
each HI job runs C_j (budget-feasibility), and by sustainability of EDF (fact F2 in Proposition 1)
it still does when the actual times are p_j <= C_j. By (i) the critical-first policy finishes every
HI job at the same time as E. QED.

## Remarks
- **The scorer cannot hurt critical jobs.** Only LO jobs are ever affected by what the learned
  network does. The network needs no retraining and no knowledge of criticality.
- **Why not let LO jobs use the slack of pending HI jobs?** Without knowing future HI releases this
  can break HI deadlines that EDF would meet. Example: HI job A (C = 10, d = 100) is pending at
  t = 0. Running LO work until t = 90 still lets A finish by 100. But a HI job B released at
  t = 91 with C = 5 and d = 100 now misses (15 units of HI work in [90, 100]), while EDF on the
  HI jobs alone runs A in [0, 10] and B in [91, 96]. Critical-first never delays pending HI work.
- **Overheads.** With a decision cost L and a switch cost delta, a HI job also pays L for every
  decision made while it is pending (including decisions triggered by LO releases) and one
  delta + L when it preempts a LO job. The statement holds if budget-feasibility is checked with
  budgets inflated by this worst case, which needs a bound on the number of releases per window.
  In the experiments (L = 3, delta = 5 ticks) we count HI misses directly.
- **Hardware.** The co-processor finds the first HI job during the guard walk it already does
  (one queue entry per clock), so a critical-first answer takes n + 2 clock cycles, like the guard
  path.
- **Checked empirically** in scripts/mixed_crit.py (zero-overhead runs): on every safe-regime
  episode whose HI sub-instance is budget-feasible, no critical-first policy misses a HI deadline.
