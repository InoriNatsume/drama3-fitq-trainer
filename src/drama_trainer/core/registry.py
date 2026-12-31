"""Registration has no import-time dependency on concrete implementations."""

from typing import Generic, TypeVar

from drama_trainer.config import EXIT_CONFIG, Failure

from .contracts import AdapterMethod, ModelBackend, OptimizerFactory, TrainHook

T = TypeVar("T")


class _Registry(Generic[T]):
    def __init__(self, slot: str) -> None:
        self.slot = slot
        self.entries: dict[str, T] = {}

    def register(self, name: str, value: T) -> T:
        if not name.strip() or name in self.entries:
            raise Failure(
                EXIT_CONFIG,
                f"Invalid or duplicate {self.slot} name: {name!r}",
                stage="config",
                component="registry",
            )
        self.entries[name] = value
        return value

    def get(self, name: str) -> T:
        try:
            return self.entries[name]
        except KeyError:
            raise Failure(
                EXIT_CONFIG,
                f"Unknown {self.slot}: {name!r}",
                stage="config",
                component="registry",
            ) from None

    def names(self) -> list[str]:
        return sorted(self.entries)


_adapters = _Registry[AdapterMethod]("adapter")
register_adapter = _adapters.register
get_adapter = _adapters.get
list_adapters = _adapters.names

_optimizers = _Registry[OptimizerFactory]("optimizer")
register_optimizer = _optimizers.register
get_optimizer = _optimizers.get
list_optimizers = _optimizers.names

_hooks = _Registry[TrainHook]("hook")
register_hook = _hooks.register
get_hook = _hooks.get
list_hooks = _hooks.names

_backends = _Registry[ModelBackend]("backend")
register_backend = _backends.register
get_backend = _backends.get
list_backends = _backends.names
