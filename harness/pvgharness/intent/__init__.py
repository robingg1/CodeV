"""Reference-Intent Grounder (opt-in: [ref_grounder].enabled / PVG_REF_GROUNDER=1 / --ref-grounder).

detect.py classifies references, sidecar.py parses coordinates and ground.py attaches the result to a run.
"""
from .detect import detect

__all__ = ["detect"]
