"""Physics step count and oracle diagnostics."""


class Evidence:
    def __init__(self, env):
        self.env = env
        self.steps = 0
        self.events = []
        self.restored_contacts = None
        self.fingers = {}
        for arm in ("left", "right"):
            joints = [j[0] for j in getattr(env.robot, arm + "_gripper")]
            roots = [joint.child_link for joint in joints]
            groups = []
            for root in roots:
                ids = {root.entity.per_scene_id}
                for _ in range(20):
                    previous = len(ids)
                    for link in getattr(env.robot, arm + "_entity").get_links():
                        parent = link.joint.parent_link
                        if parent is not None and parent.entity.per_scene_id in ids:
                            ids.add(link.entity.per_scene_id)
                    if previous == len(ids):
                        break
                groups.append(ids)
            self.fingers[arm] = groups

    def sample(self):
        self.steps += 1
        self.restored_contacts = None

    def result(self, condition=None):
        rubric = {name: bool(value) for name, value in self.env.success_rubric(condition).items()}
        return {"success": all(rubric.values()), "rubric": rubric}
