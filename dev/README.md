# dev/: development scripts (not needed for the entry)

The configs, profilers and diagnostics used while developing the entry. Every file listed here is in dev/:

- configs of earlier variants and development runs: `cfg_1447.json`, `cfg_entry_l3c.json`, `cfg_l3c_r1.json` ..
  `cfg_l3c_r6.json`, `cfg_v2b.json`, `cfg_v2c.json`, `cfg_v2e.json`, `cfg_v2f.json`, `cfg_v2g.json`, `cfg_v2m7.json`,
  `cfg_w6_loc.json` (its `stock` row is the unmodified incrop-3d-ink read used by bench/cfg_ablation.json)
- probes, profilers and timers: `probe_reader.py`, `prof_grown.py`, `profile_crop.py`, `profile_real.py` (both for the
  abandoned unroll path; bench/profile_stages.py is the maintained per-stage profile of the entry), `time_fast.py`,
  `time_v2.py`, `l3c_time.py`, `count_crops.py`
- diagnostics and checks: `diag_charts.py`, `diag_charts_g.py`, `diag_cover.py`, `diag_cover2.py`, `diag_gap.py`,
  `diag_sign.py`, `diag_stages.py`, `diag_unroll.py`, `check_norm.py`, `check_orient.py`, `l3c_check_splat.py`,
  `l3c_synth.py`, `sample_ext.py`, `summarize_proof.py`, `viz_m7.py`, `umb0841_gb.json`
- data helpers of the abandoned student path: `check_d1.py`, `d2_list_a.txt`, `train_agree.py`
- `student/`: the abandoned native-3D student (model, training, data builders, unroll, its tests), moved here from
  `ink3d/` and `tests/`; `ink3d/volume.py` keeps the reserved-region training guard it calls

They are kept as a record of how earlier numbers were produced. They are not used by the entry, by `env/repro.sh`, by
`bench/clean/run_clean.sh` or by the tests, and they are not maintained: many assume paths of the development machines
(for example `~/job`) and code versions that no longer exist. Paths inside them that start with `bench/` refer to where
the files lived before they were moved here.

What the entry needs: `ink3d/` (inference), `third_party/incrop-3d-ink` (vendored surface / sheet code), `data/umb/`
(umbilicus files), `data/reserved_manifest.json` and `env/run_reserved.sh` (the reserved-region runs), `bench/` (benchmarks and the reproduction check), `env/` and the `Dockerfile` (environment), `tests/`.
