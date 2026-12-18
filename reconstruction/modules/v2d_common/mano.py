#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read the licensed MANO_RIGHT model shared by reconstruction and export."""

import pickle
from pathlib import Path

import numpy as np


class _Ch:
    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __init__(self, x=None, *args, **kwargs):
        self._state = {"x": np.asarray(x)} if x is not None else {}

    def __setstate__(self, state):
        self._state = state if isinstance(state, dict) else {"x": state}

    def _resolve(self) -> np.ndarray:
        state = self._state
        if "x" in state:
            x = state["x"]
            return x._resolve() if isinstance(x, _Ch) else np.asarray(x)
        if "a" in state and "idxs" in state:
            a = state["a"]
            a = a._resolve() if isinstance(a, _Ch) else np.asarray(a)
            result = a.reshape(-1)[np.asarray(state["idxs"])]
            preferred_shape = state.get("preferred_shape")
            return result.reshape(preferred_shape) if preferred_shape is not None else result
        return np.array([])

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self._resolve(), dtype=dtype)

    @property
    def r(self):
        return self._resolve()


class _ManoUnpickler(pickle.Unpickler):
    """Resolve legacy chumpy arrays without registering global stub modules."""

    def find_class(self, module, name):
        if module == "chumpy" or module.startswith("chumpy."):
            return _Ch
        return super().find_class(module, name)


def _resolve_mano_right_path(root: Path) -> Path:
    candidates = (
        root / "MANO_RIGHT.pkl",
        root / "models" / "MANO_RIGHT.pkl",
        root / "mano" / "MANO_RIGHT.pkl",
    )
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not find MANO_RIGHT.pkl under {root}")


def load_mano_right_model(root: Path) -> dict[str, np.ndarray]:
    path = _resolve_mano_right_path(root)
    with path.open("rb") as f:
        raw = _ManoUnpickler(f, encoding="latin1").load()
    model = {
        "v_template": np.asarray(raw["v_template"], dtype=np.float64),
        "shapedirs": np.asarray(raw["shapedirs"], dtype=np.float64),
        "posedirs": np.asarray(raw["posedirs"], dtype=np.float64),
        "weights": np.asarray(raw["weights"], dtype=np.float64),
        "faces": np.asarray(raw["f"], dtype=np.int32),
        "parents": np.asarray(raw["kintree_table"][0], dtype=np.int32),
    }
    model["J_regressor"] = np.asarray(
        raw["J_regressor"].todense()
        if hasattr(raw["J_regressor"], "todense")
        else raw["J_regressor"],
        dtype=np.float64,
    )
    return model
