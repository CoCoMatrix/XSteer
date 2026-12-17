"""Ordered compositions of native fixture and placement outcomes."""

from robocasa.environments.kitchen.kitchen import Kitchen
from robocasa.models.fixtures import FixtureType as FT
from robocasa.models.fixtures import HingeCabinet, Microwave, OpenCabinet, SingleCabinet

from ..proposal_catalog import COMPOSITION, COMPOSITION_BASE_TASKS, PROPOSALS
from ..wording import cabinet_name, composition_instruction, drawer_name
from .common import (
    SettledReset,
    cabinet_success,
    mesh,
    place,
    place_in_receptacle,
    region_point,
    sink_to_counter_success,
)
from .sequence import OrderedEvents


class CompositionTask(SettledReset, Kitchen):
    orders = ()

    def __init__(self, variant="A", **kwargs):
        if variant not in ("A", "B"):
            raise ValueError("variant must be A or B")
        self.variant = variant
        self.order = self.orders[variant == "B"]
        self.monitor = OrderedEvents(self.order)
        self.is_mug = "mug_store" in type(self).__name__
        self.has_object = "placed" in self.order
        self.category = "mug" if self.is_mug else "bowl"
        if not any(kwargs.get(k) is not None for k in ("layout_ids", "layout_and_style_ids")):
            kwargs["layout_ids"] = [1]
        if not any(kwargs.get(k) is not None for k in ("style_ids", "layout_and_style_ids")):
            kwargs["style_ids"] = [1]
        super().__init__(**kwargs)

    def _setup_kitchen_references(self):
        super()._setup_kitchen_references()
        needs_sink = any(e.startswith("water") for e in self.order)
        self.anchor = self.get_fixture(FT.SINK if needs_sink else FT.CABINET)
        for kind, ft in [
            ("cab", FT.CABINET),
            ("drawer", FT.TOP_DRAWER),
            ("sink", FT.SINK),
            ("counter", FT.COUNTER),
        ]:
            if kind == "cab" and not (any(e.startswith("cab") for e in self.order) or self.is_mug):
                continue
            if kind == "drawer" and not any(e.startswith("drawer") for e in self.order):
                continue
            if kind == "sink" and not needs_sink:
                continue
            setattr(
                self,
                kind,
                self.register_fixture_ref(
                    kind,
                    dict(id=self.anchor)
                    if kind == "sink" and needs_sink
                    else dict(id=ft, ref=self.anchor),
                ),
            )
        self.init_robot_base_ref = self.anchor

    def _setup_scene(self):
        super()._setup_scene()
        for kind in ("cab", "drawer"):
            if hasattr(self, kind):
                getattr(self, kind).close_door(self)
        if self.is_mug:
            self.cab.open_door(self, min=1.0, max=1.0)
        if hasattr(self, "sink"):
            self.sink.set_handle_state(mode="off", env=self, rng=self.rng)

    def _get_obj_cfgs(self):
        if not self.has_object:
            return []
        placement = dict(
            fixture=self.counter if self.is_mug else self.sink,
            size=("obj", "obj"),
            pos=(0, 0),
            rotation=0,
        )
        if self.is_mug:
            placement.update(
                sample_region_kwargs=dict(ref=self.cab), pos=("ref", -1.0), offset=(0, 0.10)
            )
        cfgs = [dict(name="obj", obj_groups=mesh(self.category), placement=placement)]
        if not self.is_mug:
            cfgs.append(
                dict(
                    name="container",
                    obj_groups=mesh("tray"),
                    placement=dict(
                        fixture=self.counter,
                        sample_region_kwargs=dict(ref=self.sink, loc="right"),
                        size=("obj", "obj"),
                        pos=(0, -1.0),
                        offset=(-0.10, 0.10),
                        rotation=0,
                    ),
                )
            )
        return cfgs

    def active_events(self):
        active = set()
        for kind in ("cab", "drawer"):
            if not hasattr(self, kind):
                continue
            fixture = getattr(self, kind)
            if kind == "drawer":
                states = fixture.get_door_state(self).values()
                if all(v >= 0.95 for v in states):
                    active.add("drawer_open")
                if all(v <= 0.05 for v in states):
                    active.add("drawer_closed")
            else:
                if fixture.is_open(self):
                    active.add(kind + "_open")
                if fixture.is_closed(self):
                    active.add(kind + "_closed")
        if hasattr(self, "sink"):
            active.add("water_on" if self.sink.get_handle_state(self)["water_on"] else "water_off")
        if self.has_object:
            placed = (
                cabinet_success(self, "obj", self.cab)
                if self.is_mug
                else sink_to_counter_success(self, "obj")
            )
            if placed:
                active.add("placed")
        return active & set(self.order)

    def reset_task_history(self):
        self.monitor = OrderedEvents(self.order)

    def _after_settle(self):
        # Initially true closed/off predicates are baseline, not completion events.
        self.reset_task_history()
        self.monitor.baseline = self.active_events()

    def _post_action(self, action):
        self.monitor.observe(self.active_events())
        return super()._post_action(action)

    def _check_success(self):
        if not self.monitor.complete:
            return False
        active = self.active_events()
        # Only the last requested state per fixture must persist.
        required = {}
        for e in self.order:
            required[e.split("_")[0]] = e
        return set(required.values()) <= active

    # ------------------------------------------------------------ per-episode instruction

    def _relative(self, fixture):
        """Fixture position in the robot's start frame (x forward, y left, z up)."""
        site = self.sim.model.site_name2id("mobilebase0_center")
        base = self.sim.data.site_xpos[site]
        rot = self.sim.data.site_xmat[site].reshape(3, 3)
        return rot.T @ (self.sim.data.get_body_xpos(fixture.root_body) - base)

    def _past_microwave(self, lateral):
        for fixture in self.fixtures.values():
            if isinstance(fixture, Microwave):
                y = self._relative(fixture)[1]
                if 0.35 < abs(y) < abs(lateral) and y * lateral > 0:
                    return ", past the microwave"
        return ""

    def episode_instruction(self):
        """The instruction with this episode's cabinet and drawer named by where they are."""
        cab = drawer = None
        doors = 2
        if hasattr(self, "cab"):
            rel = self._relative(self.cab)
            doors = 1 if isinstance(self.cab, SingleCabinet) else 2
            upper = rel[2] > 0.5
            above = ""
            if upper and abs(rel[1]) >= 0.35:
                kinds = (
                    (OpenCabinet, "open shelf"),
                    (SingleCabinet, "single-door cabinet"),
                    (HingeCabinet, "double-door cabinet"),
                )
                for fixture in self.fixtures.values():
                    if fixture is self.cab:
                        continue
                    other = self._relative(fixture)
                    if abs(other[1]) < 0.35 and other[2] > 0.5:
                        above = next((n for k, n in kinds if isinstance(fixture, k)), above)
                        if above:
                            break
            cab = cabinet_name(
                doors,
                upper,
                rel[1],
                self._past_microwave(rel[1]),
                already_open=self.is_mug,
                not_above=above,
            )
        if hasattr(self, "drawer"):
            lateral = self._relative(self.drawer)[1]
            drawer = drawer_name(lateral, self._past_microwave(lateral))
        kind = "mug" if self.is_mug else ("bowl" if self.has_object else None)
        return composition_instruction(self.order, cab, drawer, doors, kind)

    def get_ep_meta(self):
        row = PROPOSALS[type(self).__name__]
        return {
            **super().get_ep_meta(),
            "lang": row["instruction_a" if self.variant == "A" else "instruction_b"],
            "sequence": self.order,
            "candidate_status": "pending_D0_subsequence_audit_and_policy_pilot",
        }

    def task_diagnostics(self):
        return dict(
            sequence=self.order,
            **self.monitor.snapshot(),
            terminal=self._check_success(),
        )

    def get_task_history(self):
        return {"monitor": self.monitor.snapshot()}

    def set_task_history(self, state):
        self.reset_task_history()
        self.monitor.restore(state["monitor"])


def solve(adapter, entry):
    """State-edit diagnostic that triggers the native outcomes in order."""
    env = adapter.env
    for event in env.order:
        if event in ("cab_open", "drawer_open", "cab_closed", "drawer_closed"):
            kind, state = event.split("_")
            fixture = getattr(env, kind)
            value = 1.0 if state == "open" else 0.0
            if kind == "drawer":
                fixture.set_door_state(min=value, max=value, env=env)
            else:
                (fixture.open_door if state == "open" else fixture.close_door)(
                    env, min=value, max=value
                )
        elif event.startswith("water"):
            env.sink.set_handle_state(mode=event.split("_")[1], env=env, rng=env.rng)
        elif env.is_mug:
            place(env, "obj", region_point(env, env.cab, "cab"))
        else:
            place_in_receptacle(env, "obj", "container")
        env.sim.forward()
        for _ in range(20):
            adapter.step(adapter.noop_action())
            if env.monitor.failed:
                raise RuntimeError(
                    f"Physical diagnostic emitted wrong-order events: {env.task_diagnostics()}"
                )
            if event in env.monitor.events:
                break
    for _ in range(15):
        if env._check_success():
            return
        adapter.step(adapter.noop_action())


REGISTERED = {}
for name, orders in COMPOSITION.items():
    row = PROPOSALS[name]
    cls = type(
        name,
        (CompositionTask,),
        dict(
            orders=orders,
            __module__=__name__,
            __doc__=(
                f"Mother task: {COMPOSITION_BASE_TASKS[name]}.\n"
                f"Change: {row['scene']}\n"
                f"Success: native {COMPOSITION_BASE_TASKS[name]} success + ordered native "
                "outcomes of the other subtasks."
            ),
        ),
    )
    globals()[name] = cls
    REGISTERED[name] = cls
SOLVERS = {name: solve for name in REGISTERED}
