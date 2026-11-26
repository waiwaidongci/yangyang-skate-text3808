"""Service package compatibility helpers."""

import importlib.abc
import importlib.util
import sys
import types


class _ServiceAliasLoader(importlib.abc.Loader):
    def create_module(self, spec):
        return types.ModuleType(spec.name)

    def exec_module(self, module):
        from src.services import training_store

        for name in dir(training_store):
            if not name.startswith("__"):
                setattr(module, name, getattr(training_store, name))
        try:
            module.__getattr__ = training_store.__getattr__
        except AttributeError:
            pass


class _ServiceAliasFinder:
    def find_spec(self, fullname, path=None, target=None):
        if not isinstance(fullname, str):
            return None
        prefix = __name__ + "."
        if fullname.startswith(prefix) and fullname.count(".") == prefix.count("."):
            return importlib.util.spec_from_loader(fullname, _ServiceAliasLoader())
        return None


if not any(isinstance(finder, _ServiceAliasFinder) for finder in sys.meta_path):
    sys.meta_path.append(_ServiceAliasFinder())
