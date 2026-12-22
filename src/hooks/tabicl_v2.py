"""Verified activation extraction & steering adapter for TabICLv2 (27.55M, d_model=512).

Verified module tree (tabicl==2.2.1, checkpoint tabicl-classifier-v2-20260212.ckpt):
  model_.row_interactor                    -> Tensor [1, n_train + n_test, 512] (pre-label-fusion)
  model_.icl_predictor.tf_icl.blocks.0..11 -> Tensor [1, n_train + n_test, 512] (post-label-fusion)
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from src.env import configure_local_caches
from src.hooks.base import BaseTFMAdapter, ExtractedBatch


VALID_TABICL_SCOPES = ("query", "context", "all")


class TabICLv2Adapter(BaseTFMAdapter):
    name = "tabicl_v2"
    d_model = 512
    available_layers = ["ROW"] + [f"ICL_L{i}" for i in range(12)]

    def __init__(self, device: str = "cuda", random_state: int = 42):
        configure_local_caches()
        from tabicl import TabICLClassifier

        self.device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        self.clf = TabICLClassifier(
            device=self.device,
            n_estimators=1,
            random_state=random_state,
        )
        # Warm up once to load model_
        rng = np.random.default_rng(0)
        X0 = rng.normal(size=(16, 4)).astype(np.float32)
        y0 = (X0[:, 0] > 0).astype(np.int64)
        self.clf.fit(X0, y0)
        self.inner_model: torch.nn.Module = self.clf.model_
        self.inner_model.eval()

    def _resolve_module(self, layer_name: str) -> torch.nn.Module:
        if layer_name == "ROW":
            return self.inner_model.row_interactor
        if layer_name.startswith("ICL_L"):
            idx = int(layer_name[5:])
            return self.inner_model.icl_predictor.tf_icl.blocks[idx]
        raise ValueError(f"TabICLv2Adapter expects 'ROW' or 'ICL_L0'..'ICL_L11', got {layer_name}")

    @staticmethod
    def _slice_stream(t: torch.Tensor, n_train: int, stream: str) -> torch.Tensor:
        if stream not in VALID_TABICL_SCOPES:
            raise ValueError(f"Unknown TabICLv2 stream/scope '{stream}'; valid: {VALID_TABICL_SCOPES}")
        if stream == "query":
            return t[0, n_train:, :]
        if stream == "context":
            return t[0, :n_train, :]
        if stream == "all":
            return t[0, :, :]
        raise ValueError(f"Unhandled TabICLv2 stream: {stream}")

    @staticmethod
    def _apply_scope_fn(
        t_mod: torch.Tensor,
        n_train: int,
        intervention_scope: str,
        fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> None:
        if intervention_scope not in VALID_TABICL_SCOPES:
            raise ValueError(
                f"Unknown TabICLv2 intervention_scope '{intervention_scope}'; valid: {VALID_TABICL_SCOPES}"
            )
        if intervention_scope == "all":
            t_mod[0, :, :] = fn(t_mod[0, :, :]).to(t_mod.dtype)
        elif intervention_scope == "context":
            t_mod[0, :n_train, :] = fn(t_mod[0, :n_train, :]).to(t_mod.dtype)
        elif intervention_scope == "query":
            t_mod[0, n_train:, :] = fn(t_mod[0, n_train:, :]).to(t_mod.dtype)

    @torch.no_grad()
    def extract_table(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        layers: list[str],
        interventions: dict[str, Callable[[torch.Tensor], torch.Tensor]] | None = None,
        intervention_scope: str = "query",  # "query" | "context" | "all"
        capture_stream: str = "query",
    ) -> ExtractedBatch:
        if intervention_scope not in VALID_TABICL_SCOPES:
            raise ValueError(
                f"Unknown TabICLv2 intervention_scope '{intervention_scope}'; valid: {VALID_TABICL_SCOPES}"
            )
        if capture_stream not in VALID_TABICL_SCOPES:
            raise ValueError(f"Unknown TabICLv2 capture_stream '{capture_stream}'; valid: {VALID_TABICL_SCOPES}")
        n_train = X_train.shape[0]
        captured: dict[str, torch.Tensor] = {}
        handles = []

        target_layers = sorted(set(layers) | set((interventions or {}).keys()))
        self.clf.fit(X_train, y_train)
        self.inner_model = self.clf.model_

        for lname in target_layers:
            mod = self._resolve_module(lname)
            interv_fn = (interventions or {}).get(lname)

            def _make_hook(name: str, fn: Callable[[torch.Tensor], torch.Tensor] | None):
                def _hook(_m, _inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    # Shape: [B=1, n_train + n_test, 512]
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
        for _rn, (_iv, sc_check) in named_interventions.items():
            if sc_check not in VALID_TABICL_SCOPES:
                raise ValueError(
                    f"Unknown TabICLv2 intervention_scope '{sc_check}' in '{_rn}'; valid: {VALID_TABICL_SCOPES}"
                )
        n_train = X_train.shape[0]
        self.clf.fit(X_train, y_train)
        self.inner_model = self.clf.model_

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
