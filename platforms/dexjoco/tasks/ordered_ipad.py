"""Native-contact iPad password variants; no injected button events."""

from dexjoco.envs.bimanual_unlock_ipad import BimanualUnlockIpadEnv

from .sequence import ButtonSequence


class OrderedIpadEnv(BimanualUnlockIpadEnv):
    """Mother task: bimanual_unlock_ipad.
    Change: password 132 or 213 with strict single-button rising edges.
    Success: native unlock plus exact sequence while grasping; errors latch.
    """

    def __init__(self, *, condition, **kwargs):
        if condition not in ("A", "B"):
            raise ValueError("Expected DP-CO-01 condition A or B")
        self.condition = condition
        self.required_password = (1, 3, 2) if condition == "A" else (2, 1, 3)
        super().__init__(password=list(self.required_password), **kwargs)
        self.sequence = ButtonSequence(self.required_password)
        self.contact_history = []
        self.grasp_steps = 0

    def reset(self, **kwargs):
        observation, info = super().reset(**kwargs)
        self.sequence = ButtonSequence(self.required_password)
        self.contact_history = []
        self.grasp_steps = 0
        return observation, info

    def _left_grasp_contacts(self):
        def belongs(body, root):
            while body and body != root:
                body = int(self.model.body_parentid[body])
            return body == root

        touched = set()
        for contact in self.data.contact[: self.data.ncon]:
            first, second = [int(self.model.geom_bodyid[g]) for g in contact.geom]
            if belongs(first, self.ipad_body_id):
                first, second = second, first
            name = self.model.body(first).name
            if belongs(second, self.ipad_body_id) and name.endswith("_left"):
                if name.startswith(("th_", "ff_", "mf_", "rf_", "allegro_palm")):
                    touched.add(name)
        return touched

    def step(self, action):
        observation, _, terminated, truncated, info = super().step(action)
        touched = self._left_grasp_contacts()
        opposed = any(n.startswith("th_") for n in touched) and any(
            not n.startswith("th_") for n in touched
        )
        self.grasp_steps = self.grasp_steps + 1 if opposed else 0
        pressed = sorted(self.button_digits[g] for g in self.pressed_buttons())
        held = self.grasp_steps >= 3
        self.contact_history.append({"pressed": pressed, "held": held})
        self.sequence.update(pressed, held=held)
        success = bool(info["is_success"] and self.sequence.complete)
        info = dict(
            info,
            native_success=bool(info["is_success"]),
            is_success=success,
            sequence=list(self.sequence.entered),
            sequence_failure=self.sequence.failure,
            grasp_contacts=sorted(touched),
        )
        return observation, float(success), terminated, truncated, info

    def rescore_history(self):
        self.sequence = ButtonSequence(self.required_password)
        self.state_machine.reset()
        previous = set()
        for event in self.contact_history:
            pressed = set(event["pressed"])
            self.sequence.update(pressed, held=event["held"])
            self.state_machine.update(sorted(pressed - previous))
            previous = pressed
        self.update_unlock_visuals()
        native = self.state_machine.is_success
        return {
            **self.get_unlock_status(),
            "native_success": native,
            "is_success": bool(native and self.sequence.complete),
            "sequence": list(self.sequence.entered),
            "sequence_failure": self.sequence.failure,
        }
