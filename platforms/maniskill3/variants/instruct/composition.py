"""Instruct/Composition entries of the ManiSkill3 scenes (see scenes.py)."""

from ._common import build_split


def build():
    return build_split("composition")
