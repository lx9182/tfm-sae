"""Verified activation extraction & steering adapter for TabPFN-v2 (7.24M, d_model=192).

Verified module tree (tabpfn==10.3.0, ModelVersion.V2):
  model_.blocks.0 .. model_.blocks.11 -> Tensor [1, n_train + n_test, n_groups + 1, 192]
  Last feature index (-1) is the target-token residual stream fed to output_projection.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from src.env import configure_local_caches
from src.hooks.base import BaseTFMAdapter, ExtractedBatch


VALID_TABPFN_SCOPES = (
    "query",
    "context",
    "all",
    "query_1feat",
    "query_features",
    "query_features_structured",
    "query_all_cells",
    "all_cells",
    "context_features",
)


class TabPFNv2Adapter(BaseTFMAdapter):
    name = "tabpfn_v2"
    d_model = 192
    available_layers = [f"L{i}" for i in range(12)]

    def __init__(self, device: str = "cuda", random_state: int = 42):
        configure_local_caches()
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion

        self.device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        self.clf = TabPFNClassifier.create_default_for_version(
            ModelVersion.V2,
            device=self.device,
            n_estimators=1,
            random_state=random_state,
        )
        # Warm up once on tiny dummy table to initialize internal model_
        rng = np.random.default_rng(0)
        X0 = rng.normal(size=(16, 4)).astype(np.float32)
        y0 = (X0[:, 0] > 0).astype(np.int64)
        self.clf.fit(X0, y0)
        self.inner_model: torch.nn.Module = self.clf.models_[0]
        self.inner_model.eval()

    def _resolve_module(self, layer_name: str) -> torch.nn.Module:
        if not layer_name.startswith("L"):
            raise ValueError(f"TabPFNv2Adapter expects layer 'L0'..'L11', got {layer_name}")
        idx = int(layer_name[1:])
        return self.inner_model.blocks[idx]

    @staticmethod
    def _slice_stream(t: torch.Tensor, n_train: int, stream: str) -> torch.Tensor:
        """Extract a flat [M, d] or cell-structured view corresponding to `stream` from [1, N, C, d]."""
        if stream not in VALID_TABPFN_SCOPES:
            raise ValueError(f"Unknown TabPFNv2 stream/scope '{stream}'; valid: {VALID_TABPFN_SCOPES}")
        d = t.shape[-1]
        if stream == "query":
            return t[0, n_train:, -1, :]
        if stream == "context":
            return t[0, :n_train, -1, :]
        if stream == "all":
            return t[0, :, -1, :]
        if stream == "query_1feat":
            return t[0, n_train:, 0, :]
        if stream == "query_features":
            return t[0, n_train:, :-1, :].reshape(-1, d)
        if stream == "query_features_structured":
            return t[0, n_train:, :-1, :]
        if stream == "context_features":
            return t[0, :n_train, :-1, :].reshape(-1, d)
        if stream == "query_all_cells":
            return t[0, n_train:, :, :].reshape(-1, d)
        if stream == "all_cells":
            return t[0, :, :, :].reshape(-1, d)
        raise ValueError(f"Unhandled TabPFNv2 stream: {stream}")

    @staticmethod
    def _apply_scope_fn(
        t_mod: torch.Tensor,
        n_train: int,
        intervention_scope: str,
        fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> None:
        """Apply intervention hook `fn` in-place to the selected slice of [1, N, C, d]."""
        if intervention_scope not in VALID_TABPFN_SCOPES:
            raise ValueError(
                f"Unknown TabPFNv2 intervention_scope '{intervention_scope}'; valid: {VALID_TABPFN_SCOPES}"
            )
        d = t_mod.shape[-1]
        if intervention_scope == "query":
            t_mod[0, n_train:, -1, :] = fn(t_mod[0, n_train:, -1, :]).to(t_mod.dtype)
        elif intervention_scope == "context":
            t_mod[0, :n_train, -1, :] = fn(t_mod[0, :n_train, -1, :]).to(t_mod.dtype)
        elif intervention_scope == "all":
            t_mod[0, :, -1, :] = fn(t_mod[0, :, -1, :]).to(t_mod.dtype)
        elif intervention_scope == "query_1feat":
            if t_mod.shape[2] <= 1:
                return
            t_mod[0, n_train:, 0, :] = fn(t_mod[0, n_train:, 0, :]).to(t_mod.dtype)
        elif intervention_scope == "query_features":
            if t_mod.shape[2] <= 1:
                return
            sl = t_mod[0, n_train:, :-1, :]
            if getattr(fn, "preserve_cell_dim", False):
                t_mod[0, n_train:, :-1, :] = fn(sl).to(t_mod.dtype)
            else:
                t_mod[0, n_train:, :-1, :] = fn(sl.reshape(-1, d)).reshape_as(sl).to(t_mod.dtype)
        elif intervention_scope == "context_features":
            if t_mod.shape[2] <= 1:
                return
            sl = t_mod[0, :n_train, :-1, :]
            if getattr(fn, "preserve_cell_dim", False):
                t_mod[0, :n_train, :-1, :] = fn(sl).to(t_mod.dtype)
            else:
                t_mod[0, :n_train, :-1, :] = fn(sl.reshape(-1, d)).reshape_as(sl).to(t_mod.dtype)
        elif intervention_scope == "query_all_cells":
            sl = t_mod[0, n_train:, :, :]
            if getattr(fn, "preserve_cell_dim", False):
                t_mod[0, n_train:, :, :] = fn(sl).to(t_mod.dtype)
            else:
                t_mod[0, n_train:, :, :] = fn(sl.reshape(-1, d)).reshape_as(sl).to(t_mod.dtype)
        elif intervention_scope == "all_cells":
            sl = t_mod[0, :, :, :]
            if getattr(fn, "preserve_cell_dim", False):
                t_mod[0, :, :, :] = fn(sl).to(t_mod.dtype)
            else:
                t_mod[0, :, :, :] = fn(sl.reshape(-1, d)).reshape_as(sl).to(t_mod.dtype)

    @torch.no_grad()
    def extract_table(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        layers: list[str],
        interventions: dict[str, Callable[[torch.Tensor], torch.Tensor]] | None = None,
        intervention_scope: str = "query",
        capture_stream: str = "query",
    ) -> ExtractedBatch:
        if intervention_scope not in VALID_TABPFN_SCOPES:
            raise ValueError(
                f"Unknown TabPFNv2 intervention_scope '{intervention_scope}'; valid: {VALID_TABPFN_SCOPES}"
            )
        if capture_stream not in VALID_TABPFN_SCOPES:
            raise ValueError(f"Unknown TabPFNv2 capture_stream '{capture_stream}'; valid: {VALID_TABPFN_SCOPES}")
        n_train = X_train.shape[0]
        captured: dict[str, torch.Tensor] = {}
        handles = []

        target_layers = sorted(set(layers) | set((interventions or {}).keys()))
        self.clf.fit(X_train, y_train)
        self.inner_model = self.clf.models_[0]

        for lname in target_layers:
            mod = self._resolve_module(lname)
            interv_fn = (interventions or {}).get(lname)

            def _make_hook(name: str, fn: Callable[[torch.Tensor], torch.Tensor] | None):
                def _hook(_m, _inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    # Shape: [B=1, n_train + n_test, n_groups + 1, 192]
                    if name in layers:
                        captured[name] = self._slice_stream(t, n_train, capture_stream).detach().float().cpu()
                    if fn is not None:
                        t_mod = t.clone()
                        self._apply_scope_fn(t_mod, n_train, intervention_scope, fn)
                        return (t_mod, *out[1:]) if isinstance(out, tuple) else t_mod
                    return None
                return _hook

            handles.append(mod.register_forward_hook(_make_hook(lname, interv_fn)))

        try:
            probs = self.clf.predict_proba(X_test)
        finally:
            for h in handles:
                h.remove()

        return ExtractedBatch(layer_acts=captured, probs=probs)

    @torch.no_grad()
    def evaluate_interventions_on_table(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test_dict: dict[str, np.ndarray],
        named_interventions: dict[str, tuple[dict[str, Callable[[torch.Tensor], torch.Tensor]] | None, str]],
    ) -> dict[str, dict[str, np.ndarray]]:
        """Fit once on (X_train, y_train) and evaluate many named (interventions, scope) configs."""
        n_train = X_train.shape[0]
        self.clf.fit(X_train, y_train)
        self.inner_model = self.clf.models_[0]

        out: dict[str, dict[str, np.ndarray]] = {}
        for run_name, (intervs, scope) in named_interventions.items():
            handles = []
            if intervs:
                for lname, fn in intervs.items():
                    mod = self._resolve_module(lname)

                    def _make_hook(fn_cur: Callable[[torch.Tensor], torch.Tensor], sc_cur: str):
                        def _hook(_m, _inp, o):
                            t = o[0] if isinstance(o, tuple) else o
                            t_mod = t.clone()
                            self._apply_scope_fn(t_mod, n_train, sc_cur, fn_cur)
                            return (t_mod, *o[1:]) if isinstance(o, tuple) else t_mod

                        return _hook

                    handles.append(mod.register_forward_hook(_make_hook(fn, scope)))
            try:
                out[run_name] = {k: self.clf.predict_proba(X_t) for k, X_t in X_test_dict.items()}
            finally:
                for h in handles:
                    h.remove()
        return out
