"""Fail-fast verification for Stage 2 B's offline/runtime feature boundary."""

from inspect import signature


def check_feature_interface(replay_features):
    """Do not let a stale module silently route all candidates to the baseline."""
    try:
        signature(replay_features).bind(None, None, None, None, set())
    except TypeError as exc:
        raise RuntimeError("B requires the five-argument confidence feature implementation") from exc
