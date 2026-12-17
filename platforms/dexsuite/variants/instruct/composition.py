"""Instruct/Composition entries of the DexSuite scenes (see scenes.py)."""

from ._common import build_split


def build():
    return build_split("composition")
