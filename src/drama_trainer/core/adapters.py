"""Per-model views of the FP32 factors created by the model backend."""

from collections.abc import Mapping
from typing import Any

from drama_trainer.config import EXIT_RUNTIME, AdapterConfig, Failure


class LoraAdapterMethod:
    def __init__(self):
        self.model = None
        self.config = None
        self._parameters = {}

    def attach(self, model: Any, config: AdapterConfig) -> Any:
        import torch

        params = {name: p for name, p in model.named_parameters() if p.requires_grad}
        if not params or any(p.dtype != torch.float32 for p in params.values()):
            raise Failure(
                EXIT_RUNTIME,
                "유효한 FP32 LoRA 파라미터가 필요합니다.",
                "train",
                "adapter",
            )
        self.model = model
        self.config = config
        self._parameters = params
        return model

    def trainable_parameters(self):
        return self._parameters.values()

    def state_dict(self):
        return {key: value.detach() for key, value in self._parameters.items()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        import torch

        if state.keys() != self._parameters.keys() or any(
            state[k].shape != p.shape or state[k].dtype != p.dtype
            for k, p in self._parameters.items()
        ):
            raise Failure(
                EXIT_RUNTIME, "어댑터 키 또는 텐서 형식 불일치", "train", "adapter"
            )
        with torch.no_grad():
            for key, param in self._parameters.items():
                param.copy_(state[key])

    def metadata(self) -> dict[str, str]:
        metadata = getattr(self.model, "adapter_metadata", None)
        if metadata is not None:
            return dict(metadata() if callable(metadata) else metadata)
        if self.config is None:
            return {}
        return {key: str(value) for key, value in self.config.model_dump().items()}

    def merge_info(self):
        return {
            k: v for k, v in self.state_dict().items() if not k.startswith("backbone.")
        }

    def overlay_info(self):
        return {k: v for k, v in self.state_dict().items() if k.startswith("backbone.")}
