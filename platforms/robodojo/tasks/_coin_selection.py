"""Color references and selection contracts without Isaac imports."""

COLORS = ("gold", "silver")


def validate_color(color):
    if color not in COLORS:
        raise ValueError(f"target_color must be one of {COLORS}")
    return color


def color_labels(seed):
    """Gold is coin0 on even seeds and coin1 on odd seeds (pilot seeds 0 and 1 unchanged)."""
    seed = int(seed)
    if seed < 0:
        raise ValueError("seed must be a nonnegative layout index")
    return dict(
        zip(COLORS, ("coin0", "coin1") if seed % 2 == 0 else ("coin1", "coin0"), strict=True)
    )


def instruction(color):
    validate_color(color)
    other = "silver" if color == "gold" else "gold"
    return (
        f"Take only the {color}-colored coin from its holder and deposit it completely "
        f"through the slot into the coin bank. Leave the {other}-colored coin in its "
        "original holder. Release the deposited coin, fully open both grippers, "
        "and return both arms to their initial poses."
    )
