# CROS-MPC R0_1

Run the planar benchmarks from this directory with the D-drive PyTorch environment. The benchmark requires an NVIDIA CUDA device, Warp 1.11, PyTorch 2.0 with CUDA, NumPy, SciPy, and Matplotlib.

~~~powershell
$python = 'D:/anaconda3/envs/pytorch2.0.0_py3.9/python.exe'
& $python main.py full
& $python main.py latency
& $python main.py latency_density
~~~

The evaluation uses 16 common holdout seeds across all ten planar controllers. Two coverage groups extend the fleet-size and membership runs to methods already represented in the nominal comparison. The runner saves per-layout records and representative state histories to results/cuda_evaluation. It resumes completed configurations and keeps the one-seed smoke run in results/cuda_smoke. Use main.py tune --method METHOD to reproduce individual development runs and main.py freeze to reproduce parameter selection. The delivered archives retain the initial results alongside the delayed-packet and degraded-braking rechecks in results/cuda_direction_confirmation. See baselines/README.md and baselines/registry.json for method sources, calibration settings, and the pretrained actor's provenance.

The CUDA kernels in cuda_planning.py evaluate sampled trajectories, scoring, and barrier feasibility. GCBF+ runs its actor with PyTorch CUDA. The planar simulator handles environment state, activation, and metric bookkeeping on the host. Controller timing includes host costs and synchronization.

After running and rendering the warehouse experiment, run report.py to produce the manuscript tables, figure PDFs, and measured result text. The generator requires the complete CUDA holdout records.

The original proposal identifier in retained GPU records is mapped to CROS-MPC at read time, so the rename preserves the measured data and permits resumption from existing checkpoints.

The retained `Fixed tube` identifier is displayed as `Fixed objective padding`, since only objective padding is fixed and the analytical execution screen remains active. `baselines/evaluation_manifest.json` records the final calibration factors, solver tolerances, checkpoint hash, runtime versions, hardware, and timing scope. The warehouse `No waiting` variant disables only its waiting-dependent risk-weight adjustment.

The final title is **CROS-MPC: Capability-Aware Right-of-Way and Delay-Aware One-Step Separation for Industrial Robot Fleets**. The strict executed-step screen exceeds the 0.05 m reserve, matching the inclusive sampled collision flag at or below 0.05 m. Use `python audit.py planar` for recovery/admission instrumentation, `python audit.py variants` for component boundary checks, and `python audit.py warehouse` with the E-drive environment for warehouse boundary checks. The instrumented timings are excluded from the dedicated latency measurements. The companion `Reproducibility.zip` includes the active code, manifest, converted actor, license, calibration/holdout records, final audits, and warehouse trajectories. Manuscript sources and submission documents are supplied separately.

Use `python audit.py summary` to classify the retained recovery outcomes without replaying simulations. It writes `results/recovery_outcome_audit.json`, deduplicating by fleet size, condition, seed, and vehicle ID. The 152 instances comprise four flagged instances, 145 unflagged completions, two unflagged withdrawals before completion, and one unflagged unfinished task at the deadline. The withdrawal classification combines final-state flags with the deterministic seeded membership schedule; it does not change recovery invocations or performance measurements.

The warehouse waiting counter is independent of the epoch-tagged role score. It counts consecutive updates whose six-sample displacement is below 0.25 m and resets on movement or completion. After sixteen updates, the lexicographically greatest current `(waiting count, -vehicle ID)` among observed unfinished neighbors reduces the risk weight by a factor of four. Table VI's Over pad counts strict Euclidean forecast-error exceedances of the issuing planner's objective padding, excluding equality. Each horizon pools all directed predictions with a recorded future state and an active predicted neighbor, using that horizon's tested count as its denominator. All empirical evaluations are simulations; controller-update timings refer to the recorded desktop implementation.

The shared warehouse environment maintains all waiting counters and exposes current entries for sensed-neighbor IDs; counters are not transmitted in motion packets or a separate implemented protocol. MuJoCo bodies have x/y slide joints and a yaw hinge, with finite lateral damping rather than a strict nonholonomic constraint. The drive clips longitudinal acceleration to profile limits, lateral damping acceleration to ±5 m/s², and desired yaw rate to ±1.6 rad/s; yaw torque is limited by the MJCF motor. Packet-age tests use deterministic historical snapshots, without network jitter, loss, reordering, or asynchronous controller execution. Rack occlusion is a geometric line-segment visibility diagnostic, with no potential-approach coverage gaps in the tested diagnostic layouts.
