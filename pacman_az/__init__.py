"""Pac-Man AlphaZero: GPU (JAX) Pac-Man environment + Gumbel AlphaZero trainer.

This package __init__ must stay import-light (no JAX): the dashboard imports
`pacman_az.maze`, which is numpy-only. Import `pacman_az.env` explicitly for the
JAX environment.
"""

__version__ = "0.1.0"
