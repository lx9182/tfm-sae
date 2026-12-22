"""Base adapter interface for extracting residual-stream activations from Tabular FMs."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class ExtractedBatch:
    """Pooled or per-query residual-stream activations for a single synthetic table."""

    # Map: layer_name -> Tensor of shape [n_test, d_model] (query-row representations)
    layer_acts: dict[str, torch.Tensor]
    probs: np.ndarray            # [n_test, n_classes] predicted probabilities


class BaseTFMAdapter(ABC):
    name: str
    d_model: int
    available_layers: list[str]

    @abstractmethod
    def extract_table(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        layers: list[str],
    ) -> ExtractedBatch:
        """Run one forward pass (n_estimators=1, no ensemble) and capture query-row activations."""
        raise NotImplementedError
