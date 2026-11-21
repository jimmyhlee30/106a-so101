"""Stand-in for torchvision (see torch/__init__.py). Installed only by `setup.sh --lite`."""
import torch  # noqa: F401  (installs the stub import hook for torchvision.* too)
from torch import _Any

__version__ = "0.0.0+so101stub"
__path__ = []


def __getattr__(name):
    if name.startswith("__") and name.endswith("__"):
        raise AttributeError(name)
    return _Any()
