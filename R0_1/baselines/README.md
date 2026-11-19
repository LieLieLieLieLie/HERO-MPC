# Recent baseline implementations

The nine comparison methods and their primary sources are recorded in `registry.json`. Publication dates refer to the peer-reviewed version. RVC-NMPC and Multi-Prio use their 2026 journal records.

The optimization methods are mathematical specializations to this benchmark's planar dynamics and physical capability limits. Each registry entry states the numerical realization, preserved mechanism, and changes from the source formulation. The finite-lattice realizations of HO-MPC and Multi-Prio share the rollout dynamics used by CROS-MPC. The GCBF+ comparison uses the authors' released DoubleIntegrator actor from commit `fb449907bdbf981aa10f0edfecca02663ddc8037`, with the retained MIT license. Its normalization and physical-action conversion appear in `neural.py`.

Calibration evaluates factors 0.5, 1 and 2 on four development cases, with seeds 211, 307, 419 and 503. The first two cases are nominal and the latter two have combined stress. Selection minimizes the mean collision rate, then maximizes collision-free completion, and breaks remaining ties using control effort. Methods without an active tuning coefficient retain factor 1. The chosen values are stored in `calibration.json`. Final layouts use separate seeds starting at 1009.

The benchmark stores unrounded episode results, all controller timings, rollout error audits, and representative state traces. Published conclusions refer to these task specializations and the released actor under the stated normalization.
