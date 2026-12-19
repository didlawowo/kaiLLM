"""Resolve the ML5 rename without hiding missing dependencies of the backend."""
from importlib import import_module


def sparse_metadata():
    root = "vllm.models.mistral"
    path = root + ".mistral5.nvidia.sparse_mqa"
    try:
        module = import_module(path)
    except ModuleNotFoundError as exc:
        if not exc.name or not exc.name.startswith(root + ".mistral5") or not (
            path == exc.name or path.startswith(exc.name + ".")
        ):
            raise
        module = import_module(root + ".mistral_large5.nvidia.sparse_mqa")
    return module.SparseMQAMetadata
