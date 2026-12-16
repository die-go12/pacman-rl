"""Compatibilidad con las entradas históricas python -m ppo.<módulo>."""
from pathlib import Path

__path__ = [str(Path(__file__).resolve().parents[1] / "agentes" / "ppo")]
