"""Planar task specializations of the cited 2025--2026 controllers."""

from .controllers import METHODS, build_baseline

BENCHMARKS = ("CROS-MPC", *METHODS)
METHOD_COLORS = dict(zip(BENCHMARKS, ("#FF6666", "#FFAA53", "#50CC55", "#3399FF", "#6666FF",
                                    "#9933FF", "#00DDDD", "#4D4D4D", "#B8860B", "#D65DB1")))


def canonical_method(method):
    """Preserve retained measurements while updating display identifiers."""
    return {"HERO-MPC": BENCHMARKS[0],
            "Fixed tube": "Fixed objective padding"}.get(method, method)


__all__ = ["METHODS", "BENCHMARKS", "METHOD_COLORS", "build_baseline", "canonical_method"]
