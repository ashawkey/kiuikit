import os
import lazy_loader

# config (~/.kiui.yaml)
from kiui.config import conf

# lazy import that equals:
# from . import op, cam, mesh, render, video, slurm, sys, dot, timer, utils, config
# from .utils import *

module_path = os.path.dirname(os.path.abspath(__file__))
submodules = sorted(
    m[:-3]
    for m in os.listdir(module_path)
    if m.endswith(".py") and not m.startswith("_")
)

# find out all public function names in utils.py without importing it
utils_path = os.path.join(module_path, "utils.py")
utils_funcnames = []
with open(utils_path, "r", encoding="utf-8") as f:
    for line in f:
        if line.startswith("def ") and not line.startswith("def _"):
            utils_funcnames.append(line.split("(")[0].split(" ")[1])

__getattr__, __dir__, _ = lazy_loader.attach(
    __name__,
    submodules=submodules,
    submod_attrs={
        "utils": utils_funcnames,
    },
)
