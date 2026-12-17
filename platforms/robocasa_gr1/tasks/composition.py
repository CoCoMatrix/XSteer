"""Composition candidate environments."""

from .fixtures import SharedFixtureTask


class GR1_composition_cup_then_can(SharedFixtureTask):
    """Mother task: PnPCupToDrawerClose + PnPCanToDrawerClose.
    Change: Combine the two fixture tasks and vary the required placement order.
    Success: native PnPCupToDrawerClose + PnPCanToDrawerClose success + ordered events.
    """


class GR1_composition_bottle_then_wine(SharedFixtureTask):
    """Mother task: PnPBottleToCabinetClose + PnPWineToCabinetClose.
    Change: Combine the two fixture tasks and vary the required placement order.
    Success: native PnPBottleToCabinetClose + PnPWineToCabinetClose success + ordered events.
    """


class GR1_composition_potato_then_milk(SharedFixtureTask):
    """Mother task: PnPPotatoToMicrowaveClose + PnPMilkToMicrowaveClose.
    Change: Combine the two fixture tasks and vary the required placement order.
    Success: native PnPPotatoToMicrowaveClose + PnPMilkToMicrowaveClose success + ordered events.
    """


class GR1_composition_cup_then_bottle(SharedFixtureTask):
    """Mother task: PnPCupToDrawerClose + PnPBottleToCabinetClose.
    Change: Combine the two fixture tasks and vary the required placement order.
    Success: native PnPCupToDrawerClose + PnPBottleToCabinetClose success + ordered events.
    """


class GR1_composition_can_then_potato(SharedFixtureTask):
    """Mother task: PnPCanToDrawerClose + PnPPotatoToMicrowaveClose.
    Change: Combine the two fixture tasks and vary the required placement order.
    Success: native PnPCanToDrawerClose + PnPPotatoToMicrowaveClose success + ordered events.
    """


class GR1_composition_wine_then_milk(SharedFixtureTask):
    """Mother task: PnPWineToCabinetClose + PnPMilkToMicrowaveClose.
    Change: Combine the two fixture tasks and vary the required placement order.
    Success: native PnPWineToCabinetClose + PnPMilkToMicrowaveClose success + ordered events.
    """
