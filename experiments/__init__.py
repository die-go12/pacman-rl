"""Conserva las rutas de importación originales, sin duplicar experimentos."""
from pathlib import Path

_root = Path(__file__).resolve().parents[1] / "experimentos"
__path__ = [str(_root), str(_root / "ppo"), str(_root / "gumbel")]
