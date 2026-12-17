"""Keep the same forty logical sample/RNG slots on 40, 56 or 80 physical devices."""

def placement(rank, world):
    if world not in (40, 48, 56, 80) or not 0 <= rank < world:
        raise ValueError((rank, world))
    pairs = world - 40
    if rank < 2 * pairs:
        return rank // 2, 2, rank % 2
    return rank - pairs, 1, 0


def source_rank(rank, world, source_world):
    slot, _, lane = placement(rank, world)
    pairs = source_world - 40
    if source_world not in (40, 48, 56, 80):
        raise ValueError(source_world)
    return 2 * slot + lane if slot < pairs else slot + pairs
