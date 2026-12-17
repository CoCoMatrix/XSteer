"""Semantic candidate environments."""

from robocasa.environments.tabletop.tabletop_24dc import (
    PretrainPnPBaseFromCuttingboardToBowlSplitA,
)

from .placement import SelectionMixin


class GR1_semantic_lobster(SelectionMixin, PretrainPnPBaseFromCuttingboardToBowlSplitA):
    """Mother task: PretrainPnPBaseFromCuttingboardToBowlSplitA.
    Change: Spawn the named generated object next to an apple.
    Success: native PretrainPnPBaseFromCuttingboardToBowlSplitA success + named category only.
    """


class GR1_semantic_artichoke(SelectionMixin, PretrainPnPBaseFromCuttingboardToBowlSplitA):
    """Mother task: PretrainPnPBaseFromCuttingboardToBowlSplitA.
    Change: Spawn the named generated object next to an apple.
    Success: native PretrainPnPBaseFromCuttingboardToBowlSplitA success + named category only.
    """


class GR1_semantic_pomegranate(SelectionMixin, PretrainPnPBaseFromCuttingboardToBowlSplitA):
    """Mother task: PretrainPnPBaseFromCuttingboardToBowlSplitA.
    Change: Spawn the named generated object next to an apple.
    Success: native PretrainPnPBaseFromCuttingboardToBowlSplitA success + named category only.
    """


class GR1_semantic_apricot(SelectionMixin, PretrainPnPBaseFromCuttingboardToBowlSplitA):
    """Mother task: PretrainPnPBaseFromCuttingboardToBowlSplitA.
    Change: Spawn the named generated object next to an apple.
    Success: native PretrainPnPBaseFromCuttingboardToBowlSplitA success + named category only.
    """


class GR1_semantic_radish(SelectionMixin, PretrainPnPBaseFromCuttingboardToBowlSplitA):
    """Mother task: PretrainPnPBaseFromCuttingboardToBowlSplitA.
    Change: Spawn the named generated object next to an apple.
    Success: native PretrainPnPBaseFromCuttingboardToBowlSplitA success + named category only.
    """


class GR1_semantic_beet(SelectionMixin, PretrainPnPBaseFromCuttingboardToBowlSplitA):
    """Mother task: PretrainPnPBaseFromCuttingboardToBowlSplitA.
    Change: Spawn the named generated object next to an apple.
    Success: native PretrainPnPBaseFromCuttingboardToBowlSplitA success + named category only.
    """
