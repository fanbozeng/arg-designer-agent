import importlib.util
import os
import sys

# Bridge local `datasets/` directory with HuggingFace `datasets` package
# so both `from datasets import Dataset` (used by sentence-transformers)
# and `from datasets.aqua_dataset import ...` (used by ARG-Designer) work together.
_LOCAL_DIR = os.path.dirname(os.path.abspath(__file__))

for _p in list(sys.path):
    if not _p:
        continue
    _abs_p = os.path.abspath(_p)
    if _abs_p == os.path.dirname(_LOCAL_DIR):
        continue
    _hf_dir = os.path.join(_abs_p, "datasets")
    _hf_init = os.path.join(_hf_dir, "__init__.py")
    if os.path.isfile(_hf_init):
        __path__ = [_LOCAL_DIR, _hf_dir]
        _spec = importlib.util.spec_from_file_location(
            "datasets",
            _hf_init,
            submodule_search_locations=__path__,
        )
        if _spec and _spec.loader:
            _spec.loader.exec_module(sys.modules[__name__])
            __path__ = [_LOCAL_DIR, _hf_dir]
            break
