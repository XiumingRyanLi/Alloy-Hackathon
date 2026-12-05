# Probe learning: expectations written before the full run

Written 5 Dec 2026, before `python -m framesafe_learn.train --iterations 25 --eval-episodes 40 --menagerie`.
A 4-iteration smoke run (10 episodes per robot) had already been seen; the full run uses the same
evaluation seeds (10001+), so treat it as a regression check, not a blind test.

| Policy | Expected acceptance | Expected moves per success |
| --- | --- | --- |
| learned | within 2.5 points of fixed | at least 15% fewer than fixed |
| fixed (±X ±Y ±Z sweep) | about 80% (failures = camera cannot see the tool) | 13 (9 probes + 4 held-out) |
| information_gain heuristic | no better than fixed | about 12 |
| random_sweep (team's current routine) | about fixed | 14 |

Oracle false passes (accepted, but truly >6 mm wrong in a 20 cm cube): 0 for every policy.
Promotion rule (in `framesafe_learn/train.py`, unchanged): acceptance ≥ fixed − 2.5 points,
≥15% fewer moves on paired successes, zero oracle false passes.
