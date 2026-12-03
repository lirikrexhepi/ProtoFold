"""Backwards-compatible alias forwarding to Pair-Guided Fragment Descent."""

from .fragment_descent import solve_fragment_descent as solve_kinfold

__all__ = ["solve_kinfold"]
