"""Binocular RGB preprocessing with lazy, stage-specific imports."""

from importlib import import_module

__all__ = [
    "StereoDepthGenerator", "StereoHandSolver", "StereoHaMeRHandsGenerator",
    "StereoObjectLifterEngine", "generate_stereo_qa_report",
]

_MODULES = {
    "StereoDepthGenerator": "StereoDepth",
    "StereoHandSolver": "StereoHaMeRHands",
    "StereoHaMeRHandsGenerator": "StereoHaMeRHands",
    "StereoObjectLifterEngine": "StereoObjectLifter",
    "generate_stereo_qa_report": "StereoQA",
}


def __getattr__(name):
    module = _MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    result = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = result
    return result
