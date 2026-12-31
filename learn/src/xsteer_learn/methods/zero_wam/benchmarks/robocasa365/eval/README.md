# RoboCasa365 evaluation

Use [the shared CLI](../../../evaluation/README.md) with the matching RoboCasa and robosuite checkout. The mobile model uses a 16-frame attention window, one frame per chunk and four controls per frame. Its 128 x 128 RGB inputs are the left and right agent views and the wrist.

The checkpoint predicts base motion, base mode, arm and gripper. The paired IO writes the simulator order of arm, gripper, base motion and base mode. It preserves the signed mode value. Use the suite instruction for variants and the native episode sentence for Standard entries that have no fixed instruction.
