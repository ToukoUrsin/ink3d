"""The abandoned native-3D student and mesh-free unroll path (Track B), moved out of ink3d/ (which keeps only what the
entry uses). Not reachable from infer.py; not run by env/repro.sh. Import as dev.student.<module> from the repository root,
e.g. python -m dev.student.train ..., python -m pytest -q dev/student.
  model.py      Student3D (3D U-Net) + StudentPredictor
  train.py      distillation training CLI
  build_d1.py   D1 targets: crops + 2D ink maps on segment meshes
  build_d2.py   D2 targets: dense crops from the incrop bridge
  unroll.py     LocalUnroll (mesh-free local charts + 2.5D readers), build_unroll CLI glue
  targets.py    target construction / sample io
  phantom.py    synthetic spiral phantom for the CPU tests
  geom_extra.py, evaluate_extra.py   helpers only this path uses (moved out of ink3d/geom.py, ink3d/evaluate.py)
"""
