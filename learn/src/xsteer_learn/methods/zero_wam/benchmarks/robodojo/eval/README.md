# RoboDojo evaluation

Use [the shared CLI](../../../evaluation/README.md) with the native simulator interpreter and a separate model interpreter. Keep the native layout set and seed manager pinned. The required control mode is joint at 25 Hz. The 64-frame window predicts one frame of four actions per call.

Use the head, left wrist and right wrist RGB views, each resized to 128 x 128 by area. Decode six arm joints per side followed by the two opening fractions. XSteer reorders these into its interleaved joint and gripper layout.

Native scene instability during reset is unscored and separately recorded. Other errors propagate. Mapping Target and Manner with `--variants` selects only their Standard parents.
