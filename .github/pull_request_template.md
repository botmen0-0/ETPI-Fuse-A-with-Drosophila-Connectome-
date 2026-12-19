## Summary
<!-- Briefly describe what changed, which roadmap step this addresses, and why. -->

- **Branch / Step**: `feature/step-XX-...`
- **Scopes touched**: <!-- e.g., sim, sensing, tier1, tier2, tier3, scheduler, runner, eval, config, tests, docs -->

## Changes
- 
- 

## Verification & "Checkpoint Passed" Checklist

### Automated Tests & Code Quality
- [ ] Fast suite passes (`pytest -m "not slow" -q`)
- [ ] Relevant PyBullet integration/validation tests pass (`pytest -v` or targeted `@pytest.mark.slow` tests)
- [ ] No hardcoded constants added outside `etip/config/default.yaml` & `etip/config/settings.py`
- [ ] Logging uses `etip.utils.logging_config.get_logger(...)` (no stray `print()` in `etip/`)

### ETIP Architectural & Experimental Invariants
- [ ] **Module isolation intact**: zero cross-imports among `tier1`, `tier2`, `tier3`, `sensing`, and `scheduler`; only `etip/runner/` wires subsystems together
- [ ] **Information-channel separation preserved**: `sense_teb()` -> Tier 2 only; forward camera -> Tier 3 only; YOLO -> metrics/telemetry only
- [ ] **Timing accuracy**: every profiled block uses `time.perf_counter_ns()` via `etip/utils/timing.py` (`time.process_time()` is NOT used anywhere)
- [ ] **Paired-seed determinism**: identical `(mode, speed, seed)` runs remain bitwise/numerically reproducible
- [ ] **Terminology**: uses `"2.5D"` (never `"pseudo-3D"`)
- [ ] **Artifact hygiene**: no `results/`, `logs/`, `*.pt` weights, `.venv/`, or video files staged (`git status` verified)
