"""Drama 3 FITQ training and inference."""

from .backend import Drama3Backend, register_drama3_backend, to_legacy_config

register_drama3_backend()

__all__ = ["Drama3Backend", "register_drama3_backend", "to_legacy_config"]
