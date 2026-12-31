# LIBERO evaluation

Use [the shared CLI](../../../evaluation/README.md) with the XSteer LIBERO adapter (`platforms/libero`) and the matching simulator configuration. The long-context model uses 64 attention frames, one frame per chunk and four controls per frame.

XSteer supplies upright front and wrist RGB. Preserve their orientation and let the core resize the observations to 128 x 128. Sample 33 uniformly spaced demonstration frames with PyAV. The seven predicted channels are six normalized OSC increments and a gripper command. Convert the gripper to the XSteer opening fraction once.

For the mapped comparison use the Standard suite with the variant suite passed as `--variants`. This selects only the parents of the evaluated variants. Omitting the mapping selects every Standard parent.
