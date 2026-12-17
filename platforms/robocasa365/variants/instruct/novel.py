"""Official held-out tasks with native instructions and success predicates."""

from platforms.robocasa365.wording import novel_instruction
from xsteer.schema.suite import NovelAudit, PlanStep, SuiteEntry

NEAREST = {
    "ArrangeTea": "PrepareCoffee",
    "BreadSelection": "SetUpCuttingStation",
    "CuttingToolSelection": "SetUpCuttingStation",
    "WashFruitColander": "WashLettuce",
    "PortionHotDogs": "PackIdenticalLunches",
}

# The task's own sentence, read from get_ep_meta() on the pinned build. Two of these
# tasks name the sampled instance, so their entry keeps the seed-independent wording
# and the simulator still provides the per-seed sentence at reset.
INSTRUCTIONS = {
    "ArrangeTea": (
        "Pick the kettle from the counter and place it on the tray. Then pick the mug "
        "from the cabinet and place it on the tray. Then close the cabinet doors."
    ),
    "BreadSelection": (
        "From the different types of pastries on the counter, select a croissant and "
        "place it on the cutting board. Then retrieve a jar of jam from the cabinet and "
        "place it alongside the croissant on the cutting board."
    ),
    # per seed: "... for cutting the eggplant / garlic / broccoli skin ..."
    "CuttingToolSelection": (
        "Place the appropriate cutting tool for cutting the vegetable on the counter on "
        "the cutting board."
    ),
    # per seed: "... put the mango, pear / orange, apple ... in the colander ..."
    "WashFruitColander": (
        "Put the colander in the sink, put the fruit from the counter in the colander, "
        "and turn on the sink faucet and pour water over the colander."
    ),
    # read from the task source: this build cannot construct the scene, because the
    # sausage category only ships aigen assets and install_semantic_assets.py installs
    # just the five Semantic categories.
    "PortionHotDogs": "Place one bun and one sausage from the bowl on each plate.",
}


def build():
    return [
        SuiteEntry(
            entry_id=f"robocasa365-{name}-A",
            platform="robocasa365",
            track="instruct",
            split="novel",
            base_task=name,
            task="DeterministicWashFruitColander" if name == "WashFruitColander" else name,
            factor_tags=["candidate"],
            instruction=novel_instruction(name, INSTRUCTIONS[name]),
            seeds=[0, 1, 2, 3, 4],
            novel_audit=NovelAudit(tier="task", nearest_seen_task=nearest),
            heldout_tasks=[name],
            reference_plan=[
                PlanStep(subtask="Complete the official task", predicate="environment_success")
            ],
        )
        for name, nearest in NEAREST.items()
    ]
