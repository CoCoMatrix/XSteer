"""Compatibility shim for OpenPI and Orbax StepMetadata."""

import pathlib

import flax.traverse_util as traverse_util
import jax
import orbax.checkpoint as ocp


def restore_params_compat(params_path, *, restore_type=jax.Array, dtype=None, sharding=None):
    """Read both older metadata dictionaries and Orbax StepMetadata."""
    params_path = pathlib.Path(params_path).resolve()
    if restore_type is jax.Array and sharding is None:
        mesh = jax.sharding.Mesh(jax.devices(), ("x",))
        sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    # Bound host-side read buffers; an unbounded restore can exhaust a shared
    # the host's RAM even when the model itself fits its accelerator.
    with ocp.Checkpointer(ocp.PyTreeCheckpointHandler(restore_concurrent_gb=4)) as ckptr:
        metadata = ckptr.metadata(params_path)
        metadata = getattr(metadata, "item_metadata", metadata)
        item = {"params": metadata["params"]}
        params = ckptr.restore(
            params_path,
            ocp.args.PyTreeRestore(
                item=item,
                restore_args=jax.tree.map(
                    lambda _: ocp.ArrayRestoreArgs(
                        sharding=sharding, restore_type=restore_type, dtype=dtype
                    ),
                    item,
                ),
            ),
        )["params"]
    flat = traverse_util.flatten_dict(params)
    if all(kp[-1] == "value" for kp in flat):
        flat = {kp[:-1]: v for kp, v in flat.items()}
    return traverse_util.unflatten_dict(flat)
