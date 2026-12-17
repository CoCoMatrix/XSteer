"""organize_table with a rebound placement order, in the mother's own wording.

The ordered-release history, stability rule and pinned layouts are those of
organize_table_semantic (validated there); only the referring expressions differ:
here every object and destination is named exactly as in the training instruction.
"""

from platforms.robodojo.tasks._rebind_catalog import table_instruction as instruction
from platforms.robodojo.tasks.organize_table_semantic import organize_table_semantic
from platforms.robodojo.tasks.organize_table_semantic import solve as _semantic_solve


class organize_table_rebind(organize_table_semantic):
    def gen_instruction(self, env_idx):
        return [instruction(self.item_order)]

    def gen_detailed_instruction(self, env_idx):
        return instruction(self.item_order)


def solve(adapter, entry):
    _semantic_solve(adapter, entry)
