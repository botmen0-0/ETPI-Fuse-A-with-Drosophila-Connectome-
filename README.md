# ETIP: Event-Triggered Intermittent Planning for CF2X Quadcopters

Simulation-only research project evaluating a 3-tier navigation stack in `gym-pybullet-drones`:

- **Tier 1 (`etip/tier1`)**: A* global planner on an inflated 2D occupancy grid (`replan_from(current_pos, goal_pos)`).
- **Tier 2 (`etip/tier2`)**: Intermittent 2D Timed Elastic Band (TEB) local planner with a Wake-and-Plan / Sleep-and-Wait state machine (constant-altitude core; optional stretch goal: 2.5D `(x, y)` planning followed by a `z(s)` altitude profile).
- **Tier 3 (`etip/tier3`)**: Bio-inspired LPLC2 looming reflex operating on a low-resolution forward grayscale camera (120 Hz), outputting per-sector expansion rates only.
- **Opportunistic Payload (`etip/scheduler`)**: YOLOv8n on a downward 640x480 RGB camera, scheduled only while Tier 2 sleeps (never feeds navigation).

## Modes

- `baseline`: Continuous TEB (~20 Hz, `sense_teb()` at each replan) + best-effort YOLO.
- `ablation`: Duty-cycled TEB + opportunistic YOLO, Tier 3 disabled.
- `proposed`: Duty-cycled TEB + Tier 3 with cooldown + opportunistic YOLO.

## CPU % and Timing Convention

Every profiled call uses `time.perf_counter_ns()` (`etip/utils/timing.py`):

```text
CPU % = (planner CPU-s + reflex CPU-s) / flight-s * 100
```

Physics, rendering, and YOLO are excluded from CPU %; YOLO inference time is reported separately.

## Module Dependency Diagram

Strict isolation rule: `tier1`, `tier2`, `tier3`, `sensing`, and `scheduler` NEVER import each other. Only `runner/` wires them together.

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
       +---------------+    |    |    |    |    |    +---------------+
       |          +---------+    |    |    |    +---------+          |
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

## Quick Verification

```bash
python -c "from etip.config.settings import load_config; print(load_config())"
python scripts/check_env.py
pytest
```

## Environment Go/No-Go Result

| Python Version Tried | Outcome | Date | Notes |
|---|---|---|---|
| 3.12.16 (`.venv`, `pybullet==3.2.7`, `gym-pybullet-drones==2.2.0`) | **GO (PASS)** | 2026-12-18 | Plan A succeeded on Python 3.12. `check_env.py` passed all 4 checks (`imports`, `torch_threads=1`, `headless_sim` 2.00s in 0.046s wall, `yolo_inference` on 640x480 RGB with `yolov8n.pt`). Plan B (Python 3.10) not needed. |

### Verified `gym-pybullet-drones==2.2.0` API (from installed source)

- **Environments** (`gym_pybullet_drones.envs`): `CtrlAviary` (RPM control, 20-float state obs per drone), `VelocityAviary`, `HoverAviary`, `MultiHoverAviary`, `BetaAviary`, built on `BaseAviary` / `BaseRLAviary`.
- **Controllers** (`gym_pybullet_drones.control`): `DSLPIDControl` (cascaded position + attitude PID for `DroneModel.CF2X` / `CF2P` via `computeControlFromState()` / `computeControl()`), `CTBRControl`, `MRACControl`, inheriting from `BaseControl`.
- **Camera functions** (`BaseAviary`): `_getDroneImages(nth_drone, segmentation=True)` (uses `pybullet.computeViewMatrix`, `pybullet.computeProjectionMatrixFOV`, and `pybullet.getCameraImage`; requires `vision_attributes=True`, defaults to `IMG_RES=[64, 48]`, forward `[1000, 0, 0]`, `fov=60.0`, `aspect=1.0`) and `_exportImage(img_type, img_input, path, frame_num)`. Because `_getDroneImages` fixes FOV/aspect/direction, ETIP's `etip/sim/cameras.py` will call `pybullet.getCameraImage` directly for custom forward grayscale (`64x48..128x96`, 120 Hz) and downward `640x480` RGB captures.

## Sensing Assumptions

### Information Channels

| Channel | Sensor Source & Format | Rate | Output | Consumer(s) |
|---|---|---|---|---|
| **Tier 3 Vision** | Forward camera (`96x72` grayscale, range `64x48..128x96`) | 120 Hz | Per-sector visual expansion rate only (no identity, no range) | Tier 3 looming reflex only |
| **`sense_teb()`** | Abstract depth/range sensor over PyBullet truth + static map | 20 Hz | Obstacle `id`, `(x, y, z)`, velocity, radius (static map unnoised) | Tier 2 TEB local planner only |
| **YOLO Payload** | Downward `640x480` RGB camera | Opportunistic (while Tier 2 sleeps) / best-effort | Bounding boxes & COCO labels (throughput metric only) | Benchmark metrics only (never feeds navigation) |

### `sense_teb` Parameters (`etip/config/default.yaml`)

| Parameter | Default | Justification |
|---|---|---|
| `fov_deg` | `120.0` | Models a realistic wide-angle forward depth camera (`+/-60 deg`) so rear/flanking threats outside the cone remain unobserved by TEB. |
| `range_m` | `6.0` | Limits detection horizon to lightweight onboard RGB-D range, preventing long-range omniscience in continuous mode. |
| `rate_hz` | `20.0` | Matches typical embedded depth-processing / obstacle-tracking cadence (~50 ms update period) used by local planners. |
| `delay_s` | `0.05` | Captures one-frame depth + clustering + state-estimation pipeline latency (`50 ms`), leaving fast `10 m/s` threats exposed if Tier 3 is absent. |
| `pos_sigma` | `0.05` | Represents `5 cm` depth-centroid localization jitter on dynamic obstacles while keeping known static map obstacles unnoised. |
| `vel_sigma` | `0.10` | Captures finite-difference velocity estimation noise (`0.10 m/s`) that degrades constant-velocity extrapolation over longer horizons. |
