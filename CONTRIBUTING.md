# ETIP Git Workflow, Branching, and Artifact Storage Guide

## 1. Repository State & Milestone Workflow

The repository on `main` already tracks source code, tests, configs, and `.gitignore`.
For clean milestone history across the 5 development phases, use feature branches per step, merge back to `main` only after that step's verification checkpoint passes, and create annotated tags on `main`:

| Milestone Tag | Scope / Completed Step |
|---|---|
| `v0.1-testbed` | Environment Go/No-Go, CF2X `EtipSimEnv`, 120 Hz + 640x480 cameras, `accept_camera_rate.py`, static/dynamic scenarios, collision & `sense_teb()` |
| `v0.2-tier3` | `tier3/looming.py` (LPLC2 optical flow), `tier3/dodge.py` (FSM + hysteresis + cooldown), `tune_theta.py` |
| `v0.3-planners` | `tier1/` (occupancy + A*), `tier2/teb.py` (`TEB-lite`), `tier2/state_machine.py`, optional `tier2/teb_sz.py` (2.5D `z(s)`) |
| `v0.4-integration` | `scheduler/` (YOLO latency + contention model), `runner/modes.py` & `runner/runner.py` (paired 3-mode integration + `--demo`) |
| `v1.0-benchmark` | Full paired-seed benchmark (`run_benchmark.py`), biostatistics & plots (`eval/stats.py`, `eval/plots.py`, `run_eval.py`), QA suites, final `README.md` |

---

## 2. Student Team Branching Strategy

Use a lightweight **GitHub Flow (Protected `main` + Step Feature Branches)** so multiple teammates can work on independent tiers (`tier1`, `tier2`, `tier3`, `scheduler`, `eval`) without breaking `main`:

1. **`main` is always runnable and green**: never commit directly to `main` once collaboration starts; merge only via Pull Request after tests pass.
2. **One branch per step or issue**:
   - Features/steps: `feature/step-05-looming`, `feature/step-08-teb`, `feature/step-10-yolo-scheduler`
   - Bug fixes / audit fixes: `fix/yolo-determinism`, `fix/tier3-floor-clamp`
   - Evaluation / docs: `docs/readme-repro`, `eval/stats-holmes-plots`
3. **Sync before branching and before PR**:
   ```bash
   git checkout main
   git pull origin main
   git checkout -b feature/step-05-looming
   ```
4. **Keep branches short-lived & module-scoped**:
   Because `tier1/`, `tier2/`, `tier3/`, `sensing/`, and `scheduler/` do not import each other, assign different subsystems to different branches to minimize merge conflicts.
5. **Merge after checkpoint passes**:
   Run `pytest -m "not slow" -q` (and step-specific PyBullet/acceptance checks), open a PR using `.github/pull_request_template.md`, get 1 peer review, merge (`--no-ff` or Squash & Merge), and delete the merged branch.

---

## 3. Commit Message Standard

Follow **Conventional Commits** (`type(scope): imperative concise summary`):

- **Allowed `type`s**: `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `chore`, `ci`, `build`
- **Allowed `scope`s**: `config`, `sim`, `sensing`, `tier1`, `tier2`, `tier3`, `scheduler`, `runner`, `eval`, `scripts`, `tests`, `repo`
- **Rules**: lowercase imperative mood, <= 72 characters on subject line, explain *why* in the body when non-obvious.

**Examples:**
- `chore(repo): initialize .gitignore for weights, videos, logs, and environments`
- `feat(tier3): implement LPLC2 radial looming detector at 120 Hz`
- `feat(tier2): add intermittent wake/sleep state machine and 2.5D z(s) profile`
- `fix(scheduler): freeze YOLO latency anchor across paired-seed trials`
- `test(runner): add headless 3s multi-mode invariant and paired-fairness checks`
- `docs(repo): add full installation, config reference, and reproduction guide`

---

## 4. Storing Large Benchmark Results & Weights (Never in Git History)

Raw simulation outputs (`results/benchmark/benchmark_trials.jsonl`, CSV logs, high-DPI plots, recorded `.mp4`/`.avi` demo videos) and pretrained model checkpoints (`*.pt`) **must never be committed into standard git history**, because binary blobs permanently bloat clones and diffs.

Choose one of two sanctioned storage mechanisms:

### Option A: GitHub / GitLab Release Assets (Recommended for Student Reports)
1. Tag the verified benchmark commit on `main`:
   ```bash
   git tag -a v1.0-benchmark -m "Milestone v1.0: paired benchmark and evaluation scripts"
   git push origin main --tags
   ```
2. Archive `results/benchmark/` (e.g., `etip_results_v1.0.tar.gz` or `.zip`) and attach it—along with `benchmark_manifest.json` and `yolov8n.pt` checksums—as an asset to the **`v1.0-benchmark` Release**.
3. Keep `results/` and `*.pt` ignored in `.gitignore`.

### Option B: Git LFS (If Large Binary Versioning Inside Repo Is Required)
1. Track binary/dataset extensions explicitly in `.gitattributes` (only if you *intentionally* want `results/` archives tracked via LFS rather than `.gitignore`):
   ```bash
   git lfs install
   git lfs track "*.mp4" "*.avi" "artifacts/*.tar.gz"
   git add .gitattributes
   ```
2. Never add `*.pt` weights or unarchived `logs/` to standard git blobs; verify with `git lfs ls-files` before pushing.
