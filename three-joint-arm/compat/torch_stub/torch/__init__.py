"""Minimal stand-in for PyTorch, installed only by `setup.sh --lite`.

LeRobot imports torch at module level all over the place, even on the motor-control path where it
is only used for type hints. On a Jetson, real PyTorch is either unavailable (JetPack 4) or a
multi-GB download of CUDA libraries the Jetson can't use. This module lets those imports succeed.

Anything that actually *computes* with torch (policies, training, datasets) will not work:
run `bash setup.sh --full` for that.
"""

import importlib.abc
import importlib.machinery
import sys
import types

__version__ = "0.0.0+so101stub"


class _Any:
    """Placeholder for any torch attribute: callable, subclassable, chainable, falsy."""

    def __init__(self, *a, **k): pass
    def __call__(self, *a, **k): return _Any()
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _Any()
    def __mro_entries__(self, bases): return (object,)
    def __or__(self, other): return self
    __ror__ = __or__
    def __getitem__(self, k): return self
    def __iter__(self): return iter(())
    def __bool__(self): return False
    def __enter__(self): return self
    def __exit__(self, *a): return False


class Tensor: pass
class dtype: pass
class Size(tuple): pass
class Generator:
    def __init__(self, *a, **k): pass
class device:
    def __init__(self, *a, **k): self.type = "cpu"


float16 = float32 = float64 = bfloat16 = half = double = dtype()
int8 = int16 = int32 = int64 = uint8 = long = bool = dtype()  # noqa: A001


def __getattr__(name):  # torch.<anything else> -> placeholder
    if name.startswith("__") and name.endswith("__"):
        raise AttributeError(name)
    return _Any()


class _StubModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _Any()


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Makes `import torch.a.b` / `from torch.a.b import X` work for any submodule."""

    prefixes = ("torch.", "torchvision.")

    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(self.prefixes):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        m = _StubModule(spec.name)
        m.__path__ = []
        return m

    def exec_module(self, module):
        pass


if not any(isinstance(f, _StubFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _StubFinder())
__path__ = []  # behave like a package

import torch.cuda as cuda  # noqa: E402
cuda.is_available = lambda: False
cuda.device_count = lambda: 0
import torch.backends.mps as _mps  # noqa: E402
_mps.is_available = lambda: False
import torch.nn as nn  # noqa: E402,F401
import torch.utils as utils  # noqa: E402,F401
import torch.backends as backends  # noqa: E402,F401
