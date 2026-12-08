"""Process-local registry of model adapters."""

from __future__ import annotations

import re

from llmeval.models.base import ModelAdapter
from llmeval.models.mock import MockModel
from llmeval.models.openai_compatible import OpenAICompatibleModel

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class ModelRegistry:
    def __init__(self) -> None:
        self._models: dict[str, ModelAdapter] = {}
        self.register(MockModel())

    def register(self, model: ModelAdapter) -> ModelAdapter:
        if not _NAME.match(model.name):
            raise ValueError(
                "model name must start with a letter or digit and contain only "
                "letters, digits, '.', '_' or '-'"
            )
        self._models[model.name] = model
        return model

    def register_openai_compatible(
        self,
        name: str,
        base_url: str,
        model_id: str,
        api_key: str = "not-needed",
    ) -> OpenAICompatibleModel:
        model = OpenAICompatibleModel(name, base_url, model_id, api_key=api_key)
        self.register(model)
        return model

    def get(self, name: str) -> ModelAdapter:
        try:
            return self._models[name]
        except KeyError as exc:
            raise KeyError(name) from exc

    def list(self) -> list[dict[str, str]]:
        return [
            {"name": model.name, "kind": model.kind}
            for model in self._models.values()
        ]
