"""ink3d: 3D ink detection for the Vesuvius 3D Ink Detection Prize.

The entry's crop predictor (ink3d/incrop.py, run by ink3d/infer.py): a single 3D CT crop (<= 2.5 mm a side, ZYX) plus
the crop's umbilicus point -> ink probability for every voxel of that crop (in-crop surface -> height-field sheets ->
reader-v3 -> recto slab). The abandoned native-3D student and unroll path is in dev/student/, outside this package.
"""
__version__ = "0.1.0"
