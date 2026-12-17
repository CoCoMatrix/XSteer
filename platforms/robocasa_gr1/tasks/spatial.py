"""Spatial candidate environments."""

from robocasa.environments.tabletop.tabletop_24dc import (
    PretrainPnPBaseFromCuttingboardToBowlSplitA,
    PretrainPnPBaseFromCuttingboardToPlateSplitA,
    PretrainPnPBaseFromPlacematToPanSplitA,
    PretrainPnPBaseFromPlateToPotSplitA,
    PretrainPnPBaseFromTrayToBasketSplitA,
    PretrainPnPBaseFromTrayToBowlSplitA,
)

from .placement import SelectionMixin


class GR1_spatial_apples_lr(SelectionMixin, PretrainPnPBaseFromCuttingboardToBowlSplitA):
    """Mother task: PretrainPnPBaseFromCuttingboardToBowlSplitA.
    Change: Place identical objects at distinct source positions.
    Success: native PretrainPnPBaseFromCuttingboardToBowlSplitA success + named instance only.
    """


class GR1_spatial_bananas_middle(SelectionMixin, PretrainPnPBaseFromTrayToBasketSplitA):
    """Mother task: PretrainPnPBaseFromTrayToBasketSplitA.
    Change: Place identical objects at distinct source positions.
    Success: native PretrainPnPBaseFromTrayToBasketSplitA success + named instance only.
    """


class GR1_spatial_oranges_front_back(SelectionMixin, PretrainPnPBaseFromPlateToPotSplitA):
    """Mother task: PretrainPnPBaseFromPlateToPotSplitA.
    Change: Place identical objects at distinct source positions.
    Success: native PretrainPnPBaseFromPlateToPotSplitA success + named instance only.
    """


class GR1_spatial_carrots_lr(SelectionMixin, PretrainPnPBaseFromPlacematToPanSplitA):
    """Mother task: PretrainPnPBaseFromPlacematToPanSplitA.
    Change: Place identical objects at distinct source positions.
    Success: native PretrainPnPBaseFromPlacematToPanSplitA success + named instance only.
    """


class GR1_spatial_identical_bowls(SelectionMixin, PretrainPnPBaseFromTrayToBowlSplitA):
    """Mother task: PretrainPnPBaseFromTrayToBowlSplitA.
    Change: Set out two identical bowls.
    Success: native PretrainPnPBaseFromTrayToBowlSplitA success + the named bowl only.
    """


class GR1_spatial_unnamed_plate_region(
    SelectionMixin, PretrainPnPBaseFromCuttingboardToPlateSplitA
):
    """Mother task: PretrainPnPBaseFromCuttingboardToPlateSplitA.
    Change: Fix two markers to the destination plate.
    Success: native PretrainPnPBaseFromCuttingboardToPlateSplitA success + marker-relative region.
    """
