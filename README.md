# ETIP: Event-Triggered Intermittent Planning for CF2X Quadcopters

A simulation-only research project evaluating a **3-tier Peek-and-Sleep navigation stack** for a Bitcraze Crazyflie 2.X (`CF2X`) quadcopter in `gym-pybullet-drones`.

---

## 1. Overview (The 3-Tier Peek-and-Sleep Idea)

In standard local motion planning, a quadcopter continuously wakes its depth sensor and numerical optimizer at a fixed rate (e.g., 20 Hz) even while flying down a predictable stretch of corridor—burning CPU cycles continuously and starving background perception workloads.

ETIP splits navigation into three isolated tiers inspired by **Peek-and-Sleep** intermittent control:

1. **Tier 1 — Global Route (`etip/tier1`)**: Plans a collision-free **2D planar** reference path once before takeoff using 8-connected A* on an inflated occupancy grid, exposing `replan_from(current_pos, goal_pos)` for dead-end recovery.
2. **Tier 2 — Duty-Cycled Local Planner (`etip/tier2`)**: Runs a lightweight Timed Elastic Band (`TEB-lite`) optimizer. In duty-cycled modes, Tier 2 **wakes**, queries `sense_teb()` **once**, plans a local segment out to lookahead $D$, and goes to **sleep**—ignoring dynamic updates while the drone tracks the planned band toward checkpoint $D$ (with optional **2.5D** `(x, y) + z(s)` altitude profiling for beams and floor blocks).
3. **Tier 3 — Low-Cost Looming Reflex (`etip/tier3`)**: Continuously watches a low-resolution (`96x72`) forward grayscale camera at **120 Hz** using a bio-inspired LPLC2 radial expansion filter. If a sudden dynamic obstacle looms into view while Tier 2 is asleep, Tier 3 triggers an immediate lateral/vertical dodge offset and wakes Tier 2 from the post-dodge state.
4. **Opportunistic Perception Payload (`etip/scheduler`)**: Runs a pretrained `YOLOv8n` detector on a downward `640x480` RGB camera **only while Tier 2 is sleeping** (using spare compute budget) and logs completed/discarded throughput without ever feeding navigation.

ETIP compares three paired-seed modes under identical worlds, seeds, and sensing channels:
- `baseline`: Continuous Tier 2 TEB (~20 Hz, calling `sense_teb()` at every replan), Tier 3 disabled, best-effort YOLO.
- `ablation`: Duty-cycled Tier 2 Wake/Sleep + opportunistic YOLO, Tier 3 disabled.
- `proposed`: Duty-cycled Tier 2 Wake/Sleep + Tier 3 looming reflex (with hysteresis & cooldown) + opportunistic YOLO.

---

## 2. Features

- **Strict Tier & Channel Isolation**: Zero cross-imports among `tier1`, `tier2`, `tier3`, `sensing`, and `scheduler`; only `etip/runner/` wires them together.
- **Deterministic Paired Seeds**: Independent RNG streams (`launch`, `sensor_noise`, `yolo_latency`, `trial`) derived from `(master_seed, trial_index, speed)` ensure identical obstacle trajectories across all modes.
- **Single-Core `perf_counter_ns()` Accounting**: Every profiled navigation/YOLO block is timed with `time.perf_counter_ns()` (never `time.process_time()`) with pinned PyTorch, OpenCV, and BLAS threads.
- **Decoupled Sim-Time YOLO Contention Model**: YOLOv8n inference runs in the single-threaded sim loop without advancing `sim_time`; simulated delivery latency combines a seeded log-normal model (with frozen median anchor) and recent planner CPU contention.
- **Optional 2.5D Vertical Clearance**: Plans `(x, y)` around full-height walls/pillars, then solves a lightweight arc-length-parameterized `z(s)` profile under overhead beams/low ceilings and over floor blocks (`tier2.enable_sz_profile`).
- **Resumable Benchmark & Biostatistical Reporting**: Full 270+ flight benchmark runner with 3-trial pilot runtime estimation, JSONL/CSV resume, Wilson 95% CIs, exact/asymptotic McNemar, Wilcoxon signed-rank, Holm correction, and PNG/PDF plots.

---

## 3. Architecture

### Module Dependency Diagram

`tier1/`, `tier2/`, `tier3/`, `sensing/`, and `scheduler/` never import one another. `eval/` only imports `etip.eval.*`. Only `etip/runner/` (`modes.py`, `runner.py`) coordinates the stack.

```text
                    +-----------------------------------+
                    |         scripts/ & tests/         |
                    +-----------------+-----------------+
                                      |
                                      v
                    +-----------------------------------+
                    |            etip/runner/           |
                    |        (modes.py, runner.py)      |
                    +--+----+----+----+----+----+----+--+
                       |    |    |    |    |    |    |
       +---------------+    |    |    |    |    +---------------+
       |          +---------+    |    |    +---------+          |
       v          v              v    v    v              v          v
  +---------+ +---------+  +------+ +------+ +------+ +---------+ +------+
  |  sim/   | |sensing/ |  |tier1/| |tier2/| |tier3/| |scheduler| |eval/ |
  +----+----+ +----+----+  +--+---+ +--+---+ +--+---+ +----+----+ +--+---+
       |           |          |        |        |          |         |
       +-----------+----------+--------+--------+----------+---------+
                                      |
                                      v
                    +-----------------------------------+
                    |    etip/config/  &  etip/utils/   |
                    |  (settings.py, timing, seeding,   |
                    |   logging_config)                 |
                    +-----------------------------------+
```

### Information-Channel Separation Table

| Channel | Sensor Source & Format | Rate | Output | Consumer(s) |
|---|---|---|---|---|
| **Tier 3 Vision** | Forward camera (`96x72` grayscale default; configurable `64x48`–`128x96`) | 120 Hz | Per-sector outward radial expansion scores (`left`, `right`, `up`, `down`) only (no identity, no range) | Tier 3 looming reflex (`etip/tier3`) only |
| **`sense_teb()`** | Abstract FOV/range/delay/noise sensor over PyBullet dynamic obstacles + known static 2D map | <= 20 Hz | Metric obstacle `id`, `(x, y, z)`, `(vx, vy, vz)`, `radius` (static map obstacles unnoised) | Tier 2 TEB (`etip/tier2`) only |
| **YOLO Payload** | Downward `640x480` RGB camera running `yolov8n.pt` | Best-effort (`baseline`) or opportunistic while Tier 2 sleeps (`ablation`, `proposed`) | Bounding boxes and COCO labels (`delivered_records`) | Throughput metrics and `--demo` visualization only (never feeds navigation) |

---

## 4. Installation

ETIP targets **Python 3.12** (`Plan A` in [environment.yml](file:///c:/Users/sktje/OneDrive/Documents/Desktop/ETPI/environment.yml), with exact pins also in [requirements.txt](file:///c:/Users/sktje/OneDrive/Documents/Desktop/ETPI/requirements.txt)).

### Option A: Conda (`environment.yml`)

**Windows (PowerShell):**
```powershell
conda env create -f environment.yml
conda activate etip
pip install -e . --no-deps
python scripts/check_env.py
```

**Linux / macOS (Bash/Zsh):**
```bash
conda env create -f environment.yml
conda activate etip
pip install -e . --no-deps
python scripts/check_env.py
```

### Option B: Python `venv` + `pip` (`requirements.txt`)

**Windows (PowerShell):**
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e . --no-deps
python scripts/check_env.py
```

**Linux / macOS (Bash/Zsh):**
```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e . --no-deps
python scripts/check_env.py
```

> **Note on `pybullet` build issues**: On systems without C++ build tools for source wheels, install prebuilt `pybullet` from conda-forge first (`conda install -c conda-forge pybullet=3.25`), then `pip install --no-deps gym-pybullet-drones==2.2.0` and remaining packages from `requirements.txt`.

### Environment Go/No-Go Result

| Python Version Tried | Outcome | Date | Notes |
|---|---|---|---|
| `3.12.16` (`.venv`, `pybullet==3.2.7`, `gym-pybullet-drones==2.2.0`) | **GO (PASS)** | 2026-12-18 | Plan A succeeded on Python 3.12. `check_env.py` passed all 4 checks (`imports`, `torch_threads=1`, `headless_sim` `2.00s` in `0.046s` wall, `yolo_inference` on `640x480` RGB with `yolov8n.pt`). Plan B (`Python 3.10`) not needed. |

**Verified `gym-pybullet-drones==2.2.0` API (from installed source):**
- Environment: `CtrlAviary` (`gym_pybullet_drones.envs.CtrlAviary`)
- Controller: `DSLPIDControl` (`gym_pybullet_drones.control.DSLPIDControl`)
- Cameras: `etip/sim/cameras.py` calls `pybullet.getCameraImage` directly with drone pose view/projection matrices to achieve custom forward (`96x72` grayscale, 120 Hz) and downward (`640x480` RGB) captures rather than the library's built-in `64x48` 24 FPS camera path.

---

## 5. Configuration

All parameters live in [etip/config/default.yaml](file:///c:/Users/sktje/OneDrive/Documents/Desktop/ETPI/etip/config/default.yaml) and are strictly validated on load into typed dataclasses in [etip/config/settings.py](file:///c:/Users/sktje/OneDrive/Documents/Desktop/ETPI/etip/config/settings.py).

<details>
<summary><strong>Complete Reference of Every Configuration Key</strong></summary>

### `sim`
| Key | Default | Description |
|---|---|---|
| `physics_hz` | `240` | PyBullet single-step physics frequency (Hz). |
| `ctrl_hz` | `48` | Nominal PID control cadence metadata (Hz). |
| `forward_cam_every_n_steps` | `2` | Physics step interval for forward camera capture (`240 / 2 = 120 Hz`). |
| `forward_cam_width` | `96` | Forward grayscale camera width in pixels (`64..128`). |
| `forward_cam_height` | `72` | Forward grayscale camera height in pixels (`48..96`). |
| `forward_cam_fov_deg` | `90.0` | Forward camera vertical/diagonal FOV in degrees. |
| `downward_cam_width` | `640` | Downward RGB payload camera width in pixels. |
| `downward_cam_height` | `480` | Downward RGB payload camera height in pixels. |
| `downward_cam_fov_deg` | `60.0` | Downward RGB camera FOV in degrees. |
| `flight_altitude_m` | `1.0` | Nominal planar cruise altitude in meters. |
| `max_flight_time_s` | `30.0` | Maximum simulated flight duration before episode timeout (s). |
| `acceptance_duration_s` | `10.0` | Simulated duration used by `scripts/accept_camera_rate.py` (s). |
| `min_rtf` | `0.50` | Minimum acceptable Real-Time Factor (`sim_time / wall_time`) floor. |
| `gui` | `false` | Launch PyBullet GUI window when `true`. |
| `always_render_forward_camera` | `false` | Optional RTF-fairness flag rendering the 120 Hz forward camera across all modes (frames still dropped in baseline/ablation). |

### `drone`
| Key | Default | Description |
|---|---|---|
| `model` | `"CF2X"` | Quadcopter airframe identifier (`CF2X`). |
| `radius_m` | `0.10` | Physical CF2X bounding radius (m). |
| `safety_margin_m` | `0.25` | Safety clearance margin added to `radius_m` (`0.35 m` collision threshold). |
| `max_speed_mps` | `3.0` | Maximum horizontal reference speed (m/s). |
| `max_accel_mps2` | `4.0` | Maximum horizontal acceleration limit (m/s^2). |

### `tier1`
| Key | Default | Description |
|---|---|---|
| `grid_resolution_m` | `0.10` | 2D occupancy grid cell size (m). |
| `inflation_radius_m` | `0.35` | Base obstacle inflation radius (m). |
| `extra_inflation_m` | `0.05` | Additional safety inflation margin beyond `radius_m + safety_margin_m` (m). |
| `waypoint_spacing_m` | `0.25` | Arc-length resampling interval along the smoothed global A* route (m). |
| `allow_diagonal` | `true` | Enable 8-connected A* search with octile heuristic. |

### `tier2`
| Key | Default | Description |
|---|---|---|
| `lookahead_m` | `4.0` | Lookahead checkpoint distance $D$ along the global A* path (m). |
| `replan_hz` | `20.0` | Continuous TEB replanning rate used in `baseline` mode (Hz). |
| `horizon_steps` | `12` | Number of TEB trajectory poses $N$. |
| `dt_s` | `0.15` | Initial time gap between adjacent TEB poses (s). |
| `dt_min_s` | `0.04` | Lower bound on TEB time gaps (s). |
| `dt_max_s` | `0.80` | Upper bound on TEB time gaps (s). |
| `max_nfev` | `25` | Maximum `scipy.optimize.least_squares` function evaluations per solve. |
| `opt_tol` | `1.0e-3` | Optimizer convergence tolerance (`ftol`/`xtol`/`gtol`). |
| `vertical_clearance_m` | `0.35` | Vertical half-band (`current_z +/- vertical_clearance_m`) for 2D obstacle projection. |
| `extra_clearance_m` | `0.10` | Additional horizontal clearance buffer in TEB obstacle penalty (m). |
| `weight_start` | `15.0` | Least-squares residual weight anchoring the initial pose. |
| `weight_end` | `15.0` | Least-squares residual weight anchoring the terminal lookahead pose. |
| `weight_obstacle` | `12.0` | Residual weight penalizing obstacle clearance violations. |
| `weight_velocity` | `6.0` | Residual weight enforcing `drone.max_speed_mps`. |
| `weight_accel` | `4.0` | Residual weight enforcing `drone.max_accel_mps2`. |
| `weight_time` | `0.35` | Time-optimality weight minimizing total segment duration. |
| `weight_smooth` | `1.20` | Path smoothness residual weight. |
| `weight_ref` | `0.35` | Global reference attraction residual weight. |
| `infeasible_cost_threshold` | `15.0` | Least-squares cost threshold above which TEB reports dead-end/infeasible. |
| `goal_tolerance_m` | `0.25` | Distance to global goal at which flight completes successfully (m). |
| `wake_distance_m` | `1.50` | Distance remaining to checkpoint $D$ triggering a scheduled wake-up (m). |
| `min_sleep_s` | `0.05` | Minimum dwell duration on a plan before checkpoint-distance wakeups are permitted (s). |
| `max_sleep_s` | `2.00` | Maximum sleep horizon fallback (s). |
| `enable_2_5d` | `false` | Stretch-goal alias enabling 2.5D `(x, y) + z(s)` profiling. |
| `enable_sz_profile` | `false` | Master switch enabling decoupled 2.5D `z(s)` altitude profiling. |
| `sz_min_altitude_m` | `0.40` | Minimum allowed altitude for `z(s)` optimization (m). |
| `sz_max_altitude_m` | `2.20` | Maximum allowed altitude for `z(s)` optimization (m). |
| `sz_max_vel_mps` | `1.50` | Maximum vertical climb/descent speed for `z(s)` (m/s). |
| `sz_max_accel_mps2` | `2.50` | Maximum vertical acceleration for `z(s)` (m/s^2). |
| `sz_weight_start` | `20.0` | `z(s)` initial altitude/velocity boundary weight. |
| `sz_weight_nominal` | `0.80` | Weight pulling `z(s)` back toward `sim.flight_altitude_m`. |
| `sz_weight_clearance` | `60.0` | Weight penalizing clearance violation below beams / above floor blocks. |
| `sz_weight_vel` | `18.0` | `z(s)` vertical speed constraint weight. |
| `sz_weight_accel` | `16.0` | `z(s)` vertical acceleration constraint weight. |
| `sz_weight_smooth` | `2.5` | `z(s)` second-difference smoothness weight. |

### `dodge`
| Key | Default | Description |
|---|---|---|
| `theta_on` | `1.30` | Looming score trigger threshold. |
| `theta_off_ratio` | `0.60` | Hysteresis release ratio (`theta_off = theta_off_ratio * theta_on`). |
| `offset_m` | `0.50` | Step escape displacement magnitude away from the strongest looming sector (m). |
| `t_hold_s` | `0.30` | Maximum hold duration for an active Tier 3 dodge override (s). |
| `t_cool_s` | `0.50` | Cooldown window blocking normal dodges (but not Tier 2 wakes) after hold release (s). |
| `escalate_ratio` | `2.00` | Multiplier (`escalate_ratio * theta_on`) permitting emergency re-dodge during cooldown. |
| `hysteresis_frames` | `3` | Consecutive frames below `theta_off` required for early hold release. |
| `symmetry_rel_tol` | `0.10` | Relative margin treating top two opposing sectors as symmetric/head-on. |
| `false_trigger_ang_rate_rps` | `0.50` | Angular rate threshold (rad/s) for tagging `"fast camera motion"` false triggers. |
| `false_trigger_texture_var` | `150.0` | Frame Laplacian variance threshold for tagging `"textured surface"` false triggers. |
| `min_override_altitude_m` | `0.40` | Floor safety clamp for vertical `"up"`-sector dodge targets (m). |
| `pitch_roll_gate_rps` | `0.65` | Body pitch/roll rate threshold (rad/s) above which looming triggers are gated (`0` disables). |

### `tier3`
| Key | Default | Description |
|---|---|---|
| `num_sectors` | `4` | Radial visual sectors (`left`, `right`, `up`, `down`). |
| `highpass_tau_s` | `0.05` | Temporal filtering time constant metadata (s). |
| `rectify_threshold` | `0.02` | Minimum outward radial flow projection before positive rectification. |
| `blur_kernel_size` | `3` | Odd Gaussian pre-blur kernel (`0` disables, odd `>= 3`). |
| `flow_downsample` | `2` | Spatial subsampling stride before DIS optical flow (`2` maps `96x72 -> 48x36`). |
| `pan_suppression` | `true` | Subtract mean frame flow vector before radial projection to reject uniform panning. |

### `sense_teb`
| Key | Default | Description |
|---|---|---|
| `fov_deg` | `120.0` | Forward horizontal detection cone width in degrees (`+/-60 deg`). |
| `range_m` | `6.0` | Maximum sensing range (m). |
| `rate_hz` | `20.0` | Maximum sensor sample update rate (Hz). |
| `delay_s` | `0.05` | Sensor pipeline delay applied via history buffer (s). |
| `pos_sigma` | `0.05` | Zero-mean Gaussian position noise std dev on dynamic detections (m). |
| `vel_sigma` | `0.10` | Zero-mean Gaussian velocity noise std dev on dynamic detections (m/s). |

### `yolo`
| Key | Default | Description |
|---|---|---|
| `model_name` | `"yolov8n.pt"` | Ultralytics YOLO weights path/name. |
| `latency_dist` | `"lognormal"` | Simulated delivery latency distribution (`"lognormal"` or `"fixed"`). |
| `median_from_measured` | `false` | If `true`, adapts sampling median to live trial measurements; keep `false` for paired determinism. |
| `fallback_median_s` | `0.025` | Fixed deterministic anchor median inference latency (s). |
| `lognormal_sigma` | `0.25` | Log-normal shape parameter for simulated YOLO latency. |
| `skip_if_sleep_lt_median` | `true` | Skip starting YOLO if `expected_remaining_sleep_s < median_s()`. |
| `discard_on_checkpoint_wake` | `false` | Whether scheduled checkpoint wakes discard pending YOLO jobs (`false` finishes undisturbed). |
| `conf_threshold` | `0.25` | Minimum YOLO confidence threshold. |
| `device` | `"cpu"` | Inference device (`"cpu"` for single-core reproducibility). |
| `torch_num_threads` | `1` | Pinned `torch.set_num_threads()` count. |
| `cv2_num_threads` | `1` | Pinned `cv2.setNumThreads()` count. |
| `max_planner_load` | `0.95` | Upper clamp on trailing planner CPU load in `latency / (1 - planner_load)`. |

### `experiment`
| Key | Default | Description |
|---|---|---|
| `master_seed` | `42` | Root seed from which all trial RNG streams are deterministically derived. |
| `n_trials` | `30` | Paired trials per `(speed, mode)` in the `main` matrix. |
| `d_sweep_n_trials` | `30` | Trials per lookahead $D$ in `d_sweep` (`proposed` at `5 m/s`). |
| `d_sweep_values_m` | `[2.0, 4.0, 6.0]` | Lookahead distances $D$ evaluated in the fixed-$D$ sweep (m). |
| `control_n_trials` | `15` | No-threat `static_corridor` control runs per run. |
| `recovery_epsilon_m` | `0.15` | Lateral corridor return threshold for path recovery RMSE (m). |
| `recovery_window_s` | `3.0` | Maximum post-dodge window for path recovery RMSE (s). |
| `sensitivity_speed_mps` | `5.0` | Threat speed used in optional `sensitivity` group (m/s). |
| `sensitivity_range_m` | `4.0` | Degraded `sense_teb.range_m` in optional `sensitivity` group (m). |
| `sensitivity_delay_s` | `0.10` | Degraded `sense_teb.delay_s` in optional `sensitivity` group (s). |
| `speeds_mps` | `[2.0, 5.0, 10.0]` | Dynamic threat speeds evaluated in `main` (m/s). |
| `modes` | `["baseline", "ablation", "proposed"]` | Modes compared per paired seed. |
| `scenarios` | `["static_corridor", "dynamic_crossing", "cluttered_slalom"]` | Built-in scenario list. |

### `scenario`
| Key | Default | Description |
|---|---|---|
| `corridor_length_m` | `12.0` | Corridor length from start to goal region (m). |
| `corridor_half_width_m` | `2.2` | Corridor half-width bounding side walls (m). |
| `wall_thickness_m` | `0.24` | Corridor wall thickness (m). |
| `wall_height_m` | `2.0` | Height of full-height corridor walls and pillars (m). |
| `pillar_half_extent_m` | `0.30` | Half-extent of square static pillars (m). |
| `num_pillars` | `4` | Number of static corridor/slalom pillars. |
| `dynamic_sphere_radius_m` | `0.15` | Radius of launched dynamic obstacle spheres (m). |
| `warning_distance_m` | `3.0` | Spawn distance from predicted intercept along drone path (m). |
| `launch_t_min_s` | `1.5` | Earliest dynamic threat launch time (s). |
| `launch_t_max_s` | `3.5` | Latest dynamic threat launch time (s). |
| `num_dynamic_threats` | `2` | Number of dynamic sphere threats launched per crossing episode. |
| `num_ground_targets` | `4` | Number of COCO-detectable downward ground targets placed in the scene. |
| `enable_2_5d_layout` | `false` | Add overhead beam, floor block, and low ceiling obstacles (`vertical_corridor` sets `true`). |

### `logging`
| Key | Default | Description |
|---|---|---|
| `level` | `"INFO"` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`). |
| `log_dir` | `"logs"` | Output directory for structured JSONL log files. |
| `results_dir` | `"results"` | Root directory for benchmark outputs, evaluation tables, and figures. |
| `console` | `true` | Emit structured console log lines. |
| `file` | `true` | Write JSONL log files to `log_dir`. |

</details>

---

## 6. Running ETIP

All commands assume your Conda (`conda activate etip`) or virtual environment (`.venv`) is active. On Windows PowerShell and Linux/macOS Bash/Zsh, `python` syntax is identical once the environment is activated (shown explicitly where platform paths or env vars differ).

### A. Camera Rendering Rate Acceptance Test (120 Hz + RTF Check)
- **Windows (PowerShell):** `python scripts/accept_camera_rate.py --duration 10 --min-rtf 0.50`
- **Linux / macOS:** `python scripts/accept_camera_rate.py --duration 10 --min-rtf 0.50`

### B. Threshold Tuning (`theta_on`) & No-Threat Control Sweep
Runs static-corridor no-threat control flights plus 2/5/10 m/s threat sweeps, exports `results/theta_tuning/theta_sweep.json` and PNG plots, and optionally updates `dodge.theta_on` in `default.yaml`:
- **All OS (dry run without editing YAML):**
  ```bash
  python scripts/tune_theta.py --control-seeds 5 --threat-seeds 3 --no-save
  ```
- **All OS (tuning and saving recommended `theta_on`):**
  ```bash
  python scripts/tune_theta.py --control-seeds 5 --threat-seeds 3
  ```

### C. No-Threat Control Only (Benchmark Control Group)
Runs only the no-threat `static_corridor` control group (`control_n_trials=15` by default) via the benchmark runner:
```bash
python scripts/run_benchmark.py --groups control --control-n 15 --workers 1 --skip-pilot --output-dir results/control_only
```

### D. Single Headless Trial
```bash
python -m etip.runner.runner --mode proposed --scenario dynamic_crossing --speed 5.0 --D 4.0 --seed 0 --no-gui
```

### E. Interactive `--demo` Mode (GUI + Side Telemetry Window)
Displays PyBullet GUI trajectory lines, mode state (`WAKE`/`SLEEP`/`DODGE`), and live annotated downward YOLO detections:
```bash
python -m etip.runner.runner --mode proposed --scenario dynamic_crossing --speed 5.0 --seed 0 --demo
```
*(In headless Linux SSH/Docker environments without an X display, pass `--no-gui` instead of `--demo`.)*

### F. Full Benchmark Matrix (with 3-Trial Pilot & Resume Support)
1. **Run 3-trial pilot** to print per-trial runtime and total wall-time estimate:
   ```bash
   python scripts/run_benchmark.py --pilot-only --workers 1
   ```
2. **Run or resume full benchmark** (automatically skips already-saved trials in `benchmark_trials.jsonl`; keep `--workers 1` for accurate single-core CPU % metrics, or use e.g. `--workers 4` for collision-outcome sweeps):
   ```bash
   python scripts/run_benchmark.py --workers 1
   ```
3. **Optional 2D-hold vs. 2.5D vertical corridor comparison**:
   ```bash
   python scripts/benchmark_25d.py --mode ablation --n-trials 3 --speed 5.0
   ```

---

## 7. Running Tests

Test configuration is defined in [pytest.ini](file:///c:/Users/sktje/OneDrive/Documents/Desktop/ETPI/pytest.ini). Slow PyBullet simulation and YOLO-weight tests are tagged `@pytest.mark.slow`.

### Fast Unit, Negative & Mocked Validation Suite (no PyBullet GUI / no internet)
- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -m "not slow" -q
  ```
- **Linux / macOS:**
  ```bash
  pytest -m "not slow" -q
  ```

### Full Test Suite (Unit + Negative + Headless PyBullet Integration + Validation)
- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -v
  ```
- **Linux / macOS:**
  ```bash
  pytest -v
  ```

---

## 8. Reproducing the Report's Results (Exact Commands and Seeds)

Every trial seed stream is deterministically derived from `experiment.master_seed: 42`, `speed_mps`, and `trial_index`:
- **Main matrix**: `experiment_group="main"`, `scenario="dynamic_crossing"`, `speeds=[2.0, 5.0, 10.0]`, `modes=["baseline", "ablation", "proposed"]`, paired seeds `0..29` (`n_trials=30` -> 270 flights).
- **No-threat control**: `experiment_group="control"`, `scenario="static_corridor"`, `mode="proposed"`, `speed=5.0`, seeds `0..14` (`control_n_trials=15` -> 15 flights).
- **Fixed-$D$ sweep**: `experiment_group="d_sweep"`, `scenario="dynamic_crossing"`, `mode="proposed"`, `speed=5.0`, $D \in \{2.0, 4.0, 6.0\}\text{ m}$, seeds `0..29` (`d_sweep_n_trials=30` -> 90 flights; pass `--d-sweep-n 15` if using the 15-trial option).

**Exact end-to-end reproduction sequence (Windows / Linux / macOS with activated environment):**
```bash
# 1. Verify environment and 120 Hz camera RTF
python scripts/check_env.py
python scripts/accept_camera_rate.py --duration 10 --min-rtf 0.50

# 2. Tune theta_on and generate theta_sweep.json (control seeds 0..4, threat seeds 0..2)
python scripts/tune_theta.py --control-seeds 5 --threat-seeds 3

# 3. Run full paired-seed benchmark (serial --workers 1 for clean single-core CPU % accounting)
python scripts/run_benchmark.py --groups main control d_sweep --n-trials 30 --d-sweep-n 30 --control-n 15 --workers 1

# 4. Compute Wilson CIs, McNemar, Wilcoxon, Holm tests, and PNG/PDF figures
python scripts/run_eval.py --trials-jsonl results/benchmark/benchmark_trials.jsonl --theta-sweep results/theta_tuning/theta_sweep.json --output-dir results/benchmark/eval
```

*(Note: to run the optional degraded-sensor sensitivity test as well, include `--include-sensitivity` in step 3.)*

---

## 9. Metric Definitions

All metrics are implemented in [etip/utils/timing.py](file:///c:/Users/sktje/OneDrive/Documents/Desktop/ETPI/etip/utils/timing.py), [etip/sim/collision.py](file:///c:/Users/sktje/OneDrive/Documents/Desktop/ETPI/etip/sim/collision.py), and [etip/eval/metrics.py](file:///c:/Users/sktje/OneDrive/Documents/Desktop/ETPI/etip/eval/metrics.py):

- **CPU % (Single-Core Energy Proxy)**:
  $$\text{CPU \%} = \frac{\text{planner\_cpu\_s} + (\text{z\_profile\_cpu\_s}) + \text{reflex\_cpu\_s}}{\text{flight\_sim\_seconds}} \times 100$$
  Measured with `time.perf_counter_ns()`. PyBullet physics, camera rendering, collision queries, and YOLOv8n compute are strictly excluded (`yolo_inference_s` / `yolo_cpu_percent` is reported in its own separate column).
- **Collision**: Occurs on the first 240 Hz step where Euclidean center-to-surface distance is **strictly less** than `drone.radius_m + drone.safety_margin_m` (`0.10 + 0.25 = 0.35 m` by default), checked identically across all three modes via `check_collision()`.
- **Path Recovery RMSE**: Computed **only** across trials where at least one Tier 3 dodge fired (reporting sample size $n$). Measures the $(x, y)$ root-mean-square distance from the flown trajectory to the pre-dodge reference polyline (active TEB band concatenated with the downstream global A* tail) from dodge trigger $t_0$ until returning within `recovery_epsilon_m` (`0.15 m`) after leaving the corridor or until `recovery_window_s` (`3.0 s`) elapses.
- **YOLO Simulated FPS & Discard Rate**:
  $$\text{Simulated FPS} = \frac{\text{yolo\_completed}}{\text{flight\_sim\_seconds}}, \qquad \text{Discard Rate} = \frac{\text{yolo\_discarded}}{\text{yolo\_started}}$$
  Completed jobs finish at `sim_time + simulated_latency_s`; pending jobs are discarded on Tier 3 dodge interrupts or dead-end wakes (and optionally on checkpoint wakes if `yolo.discard_on_checkpoint_wake: true`).

---

## 10. Known Limitations

- **Simulation-Only Validation**: Dynamics, aerodynamics, and sensor feeds run exclusively in PyBullet (`CF2X` via `gym-pybullet-drones`); real-world rotor wash, battery voltage sag, and motion blur are not modelled.
- **Abstract `sense_teb()` Sensor**: `sense_teb()` synthesizes 3D obstacle states from PyBullet ground truth degraded by cone (`120 deg`), range (`6.0 m`), rate (`20 Hz`), delay (`50 ms`), and Gaussian noise rather than running live onboard RGB-D stereo SLAM or point-cloud clustering.
- **Modelled YOLO Latency & Single-Core Contention Proxy**: YOLOv8n delivery latency uses a seeded log-normal model anchored to a frozen deterministic `fallback_median_s` (`0.025 s` default) divided by `(1 - planner_load)`, which approximates RTOS preemption rather than true OS thread/GPU scheduling.
- **TEB-Lite Simplifications**: `tier2/teb.py` optimizes a holonomic `(x, y)` band with `scipy.optimize.least_squares`; `tier2/teb_sz.py` solves 2.5D clearance sequentially rather than full 6-DOF SE(3) spline optimization, and high-speed (`10 m/s`) threats with `~0.3 s` warning (`3.0 m`) remain near the physical maneuverability boundary.
- **Hardware Scaling**: `scripts/run_benchmark.py` assumes single-core thread pinning (`--workers 1`) for clean `perf_counter_ns()` CPU % measurements; parallel runs (`--workers > 1`) introduce cross-process cache/CPU contention.

---

## 11. Troubleshooting

- **Installation or `pybullet` wheel build fails**:
  Install `pybullet` from conda-forge first (`conda install -c conda-forge pybullet=3.25`), install `gym-pybullet-drones` with `--no-deps`, verify with `python scripts/check_env.py`, and ensure Python 3.12 (not 3.13+) is active.
- **Low RTF in `accept_camera_rate.py` or `run_trial` (FAILED RTF floor)**:
  Reduce forward camera resolution in [etip/config/default.yaml](file:///c:/Users/sktje/OneDrive/Documents/Desktop/ETPI/etip/config/default.yaml) (e.g., `forward_cam_width: 64`, `forward_cam_height: 48`), or increase `sim.forward_cam_every_n_steps` from `2` to `3` or `4`. Ensure `sim.gui: false` and `yolo.torch_num_threads: 1`.
- **No YOLO detections (`yolo_completed == 0` or zero boxes)**:
  Verify `yolov8n.pt` exists at the repository root (or configured `yolo.model_name`), ensure `scenario.num_ground_targets > 0`, and check whether `yolo.skip_if_sleep_lt_median: true` with a high `fallback_median_s` causes short sleep segments to skip scheduling.
- **Matplotlib/Qt or headless GUI crashes on Linux/WSL**:
  Use `--no-gui` when running headless trials and keep `Agg` backend for `tune_theta.py` / `run_eval.py`.

---

## 12. Future Enhancements

- **Adaptive Lookahead $D$**: Dynamically scale `tier2.lookahead_m` with forward speed, local obstacle density, and recent Tier 3 trigger frequency to optimize sleep duration vs. maneuver safety.
- **Formal Oscillation & Stability Guarantees**: Add dwell-time and Lyapunov-style convergence bounds across Tier 3 dodge -> Tier 2 post-dodge recovery handoffs to rule out chattering near cluttered walls.
- **Multi-UAV Coordination**: Extend `sense_teb()` and `teb.py` with inter-agent state broadcasts and reciprocal collision constraints for multi-CF2X teams.
- **Domain-Specific SAR Datasets**: Fine-tune YOLOv8n on aerial search-and-rescue benchmarks (VisDrone / SARD) and evaluate variable sleep-window batching across resolutions.
- **Multi-Modal Perception**: Fuse event-camera / optical-flow looming cues with sparse LiDAR or monocular depth estimators to replace the synthetic `sense_teb()` abstraction in hardware-in-the-loop testing.
