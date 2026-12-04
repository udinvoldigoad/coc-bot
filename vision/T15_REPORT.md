# T15 runtime vision regressions

Base: integration `3ecf82f`, merged before edits. Changes are restricted to
`vision/`; template PNGs, approval labels/manifests and review images are unchanged.

- Army: all 52 original `bases/` fixtures return eight slots, in order:
  dragon=9, pekka=2, wall_breaker=5, barbarian_king=1, archer_queen=1,
  clone=2, haste=1, lightning=4; every slot is ready.
- Missing Canny card contours fall back to the matched icon's column with
  `ARMY_SLOT_WIDTH/HEIGHT * ScreenProfile.scale`, anchored at the army region top.
  Column/overlap suppression, digit coverage checks and saturation checks remain active.
- General TemplateMatcher loads 24 templates and excludes `auto_buildings` from
  both catalog and legacy manifest inputs. BuildingMatcher still accepts exactly
  18 AirDefense + 5 TownHall templates through the existing signature/hash checks.
- BuildingMatcher reuses its executor; ordered map preserves serial output.
  The bounded scale cache is now per instance, avoiding the old global method
  cache's strong references to matchers. GC finalization shuts down the executor
  without retaining the matcher; the regression joins its threads after cleanup.
- Persistent-pool measurement on base_001..005, one warmup, no concurrent test
  process from this worker: median 0.605324s with four workers, 0.319514s with eight.
  Default workers changed to eight; the existing 0.4s budget was not relaxed.
- `pytest -q vision/`: **249 passed in 364.43s**, with
  `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`.
- Full `pytest -q`: **623 passed, 1 skipped in 333.11s**, with the same
  environment, using the required main-repository venv interpreter at
  `D:\Poject-2026\Clash-of-Clans-AutoPilot\.venv\Scripts\python.exe`.
- Final warmed `BuildingMatcher.find` benchmark after pytest exited: base_001..005,
  three rounds, one initial warmup, eight workers. Round medians: 0.249951s,
  0.293115s, 0.295004s; overall median 0.292244s, min 0.232689s, max 0.323373s.
  All 15 samples were below 0.4s; existing budget tests passed in both complete
  test runs. Measurements are local CPU timings, not a projection for the phone.

Known pre-existing limitation outside the 52 original-resolution acceptance set:
at 50% resize, base_003's dragon count is unreadable with both contour and fallback
paths. The scaled fallback regression preserves that conservative count=0,
ready=False result rather than inventing a count. All eight icons still match.
