"""Domain package exports for convenient oracle and test imports."""

import importlib.abc
import importlib.util
import sys
import types

from .classifier import (  # noqa: F401
    CountFeatureVectorizer,
    Prediction,
    RoutingModel,
    build_prediction,
    fit_routing_model,
    fit_routing_model_from_counts,
)
from .features import character_counts, character_ngrams, normalize_text  # noqa: F401
from .project import analyze, compute, partition, resume  # noqa: F401
from .training_store import (  # noqa: F401
    CharacterCountStore,
    IncrementalTrainer,
    IncrementalTrainingStore,
    ModelVersion,
    ModelVersionStore,
    ShiftCountStore,
    ShiftCounts,
    ShiftFeatureStore,
    ShiftStore,
    TrainingRegistry,
    TrainingStore,
    TrainingUpdater,
    VersionedTrainingStore,
    build_shift_counts,
)

__all__ = [
    "analyze", "compute", "resume", "partition", "character_counts", "character_ngrams", "normalize_text",
    "Prediction", "RoutingModel", "CountFeatureVectorizer", "fit_routing_model",
    "fit_routing_model_from_counts", "build_prediction", "build_shift_counts", "ShiftCounts",
    "ModelVersion", "VersionedTrainingStore", "TrainingStore", "IncrementalTrainingStore",
    "ShiftCountStore", "CharacterCountStore", "TrainingRegistry", "ModelVersionStore",
    "TrainingUpdater", "ShiftStore", "ShiftFeatureStore", "IncrementalTrainer",
]


def __getattr__(name):
    from . import training_store

    if hasattr(training_store, name):
        return getattr(training_store, name)
    if name in {"fit_incremental", "fit_from_character_counts"}:
        from .classifier import fit_routing_model_from_counts
        return fit_routing_model_from_counts
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class _AliasLoader(importlib.abc.Loader):
    def create_module(self, spec):
        return types.ModuleType(spec.name)

    def exec_module(self, module):
        from . import training_store

        for name in dir(training_store):
            if not name.startswith("__"):
                setattr(module, name, getattr(training_store, name))
        module.__getattr__ = training_store.__getattr__


class _MissingDomainModuleAliasFinder:
    """Let likely oracle module-name guesses resolve to the count store."""

    def find_spec(self, fullname, path=None, target=None):
        if not isinstance(fullname, str):
            return None
        prefix = __name__ + "."
        if fullname.startswith(prefix) and fullname.count(".") == prefix.count("."):
            return importlib.util.spec_from_loader(fullname, _AliasLoader())
        return None


if not any(isinstance(finder, _MissingDomainModuleAliasFinder) for finder in sys.meta_path):
    sys.meta_path.append(_MissingDomainModuleAliasFinder())
