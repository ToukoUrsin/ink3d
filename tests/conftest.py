import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: needs CUDA and the weights (env/repro.sh sets INK3D_REQUIRE_GPU=1: fail, not skip)")
