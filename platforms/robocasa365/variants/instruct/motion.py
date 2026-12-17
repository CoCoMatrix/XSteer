"""Motion variants with observable success conditions."""

from platforms.robocasa365.proposal_catalog import PROPOSALS

from ._proposals import placement_entries


def build():
    return placement_entries(
        "motion",
        {name: ("A",) for name, row in PROPOSALS.items() if row["split"] == "Motion"},
        accepted=True,
    )
