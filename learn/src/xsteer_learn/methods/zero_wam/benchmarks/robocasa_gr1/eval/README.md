# RoboCasa GR1 evaluation

This is a new evaluation adapter derived from the [training action contract](../code/action_contract.py) and XSteer's GR1 policy IO. It has not been validated with a production checkpoint in the physical simulator. Use [the shared CLI](../../../evaluation/README.md) and inspect a closed-loop rollout before reporting scores.

Use the upright ego RGB view at 128 x 128. Match training by resizing with area interpolation and rounding 33 uniformly spaced demonstration indices. The 64-frame window uses two-frame chunks and four controls per frame. Execute four initial actions and eight per subsequent chunk.

The 30-channel head carries 29 active targets. The adapter checks the raw indices and model slots against the trainer before loading the quantiles. The XSteer interface receives absolute arm joints, the two six-channel Fourier hands and the three waist targets. It leaves neck and leg channels untouched.
