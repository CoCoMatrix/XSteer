"""Named variants for tiered receptacles with valid source and target supports."""

from pathlib import Path

from robocasa.environments.tabletop.tabletop_pnp import (
    PnPObjectsShelfLevelToLevel,
    PnPObjectsShelfToCounter,
    PnPObjectsTieredBasketLevelToLevel,
    PnPObjectsTieredBasketToCounter,
)
from robocasa.models import assets_root
from robocasa.utils import object_utils as OU

from .diagnostics import into_container


class SupportedSource:
    source_sites = None

    def __init__(self, target_level=None, **kwargs):
        # One entry means one goal: pinning the level keeps the task's own sentence,
        # and therefore the entry instruction, identical across seeds.
        self.pinned_target_level = target_level
        super().__init__(**kwargs)

    def _reset_internal(self):
        super()._reset_internal()
        self.sim.forward()
        source = self.objects["obj_container"]
        target = getattr(self, "target_site_id", None)
        initial = source.closest_spawn_id(self, self.objects["obj"])
        physical = self.sim.get_state().flatten().copy()
        supported = []
        # The native sampler disables the occupied source spawn for target sampling.
        for site in self.source_sites or range(len(source.spawns)):
            if self._source_supports(site):
                supported.append((site, physical))
                continue
            into_container(self, "obj", "obj_container", site=site)
            if self._source_supports(site):
                supported.append((site, self.sim.get_state().flatten().copy()))
            self.sim.set_state_from_flattened(physical)
            self.sim.forward()
            self.update_state()

        if not supported:
            raise ValueError("Tiered source has no supported object placement")
        if target is not None:
            if len(supported) < 2:
                raise ValueError("Level transfer requires two supported levels")
            sites = [site for site, _ in supported]
            pinned = self.pinned_target_level
            if pinned is not None:
                if pinned not in sites:
                    raise ValueError(f"Pinned target level {pinned} is not supported here")
                target = pinned
            else:
                target = (
                    target
                    if target in sites and target != initial
                    else next(site for site in sites if site != initial)
                )
            self.target_site_id = int(target)

        placements = {site: state for site, state in supported if site != target}
        position = placements.get(initial)
        if position is None:
            site = max(
                placements,
                key=lambda i: self.sim.data.get_geom_xpos(source.spawns[i].get("name"))[2],
            )
            position = placements[site]
        self.sim.set_state_from_flattened(position)
        self.sim.forward()
        self.update_state()

    def _source_supports(self, site):
        source = self.objects["obj_container"]
        obj = self.objects["obj"]
        return (
            source.closest_spawn_id(self, obj) == site
            and self.check_contact(source, obj)
            and OU.check_obj_in_receptacle(self, "obj", "obj_container")
            and not OU.check_obj_fixture_contact(self, "obj", self.counter)
        )


class DistinctLevelTransfer(SupportedSource):
    def _get_obj_cfgs(self):
        configs = super()._get_obj_cfgs()
        for config in configs:
            if config["name"] == "obj":
                model = Path(assets_root) / "objects" / "lightwheel" / self.source_model
                config["placement"]["try_to_place_in"] = str(model)
        return configs


class ShelfToCounterSupported(SupportedSource, PnPObjectsShelfToCounter):
    """Mother task: PnPObjectsShelfToCounter.
    Change: Start the object on a supported level of the shelf.
    Success: native PnPObjectsShelfToCounter success + supported source at reset.
    """


class TieredBasketToCounterSupported(SupportedSource, PnPObjectsTieredBasketToCounter):
    """Mother task: PnPObjectsTieredBasketToCounter.
    Change: Start the object on a supported level of the tiered basket.
    Success: native PnPObjectsTieredBasketToCounter success + supported source at reset.
    """


class ShelfLevelToLevelDistinct(DistinctLevelTransfer, PnPObjectsShelfLevelToLevel):
    """Mother task: PnPObjectsShelfLevelToLevel.
    Change: Place a low two-tier shelf toward the back of the counter.
    Success: native PnPObjectsShelfLevelToLevel success + distinct supported sites at reset.
    """

    source_model = "tiered_shelf/Shelf020/model.xml"
    reset_visible_objects = ("obj",)

    def _get_obj_cfgs(self):
        configs = super()._get_obj_cfgs()
        for config in configs:
            if config["name"] == "obj":
                config["placement"].update(pos=(0.0, 0.65), size=(0.62, 0.27), rotation=0)
        return configs

    def reset_issues(self):
        shelf = self.objects["obj_container"]
        source = shelf.closest_spawn_id(self, self.objects["obj"])
        if source == self.target_site_id or not self._source_supports(source):
            return ["object is not supported on a distinct source shelf level"]
        return []


class TieredBasketLevelToLevelDistinct(DistinctLevelTransfer, PnPObjectsTieredBasketLevelToLevel):
    """Mother task: PnPObjectsTieredBasketLevelToLevel.
    Change: Pin TieredBasket013 and choose supported, distinct source and target levels.
    Success: native PnPObjectsTieredBasketLevelToLevel success + distinct supported sites at reset.
    """

    source_model = "tiered_basket/TieredBasket013/model.xml"
