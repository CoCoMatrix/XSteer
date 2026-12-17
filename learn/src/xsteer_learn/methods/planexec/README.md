# planexec: planner + executor baseline

S2 (the planner) produces subtask text or a canvas, and S1 (the executor) outputs joint actions following the instruction. This directory contains only S1 training: data conversion, training configs, and training scripts.

| Part | Location |
|---|---|
| S1 training | This directory |
| S1 evaluation wrapper | `learn/policies/planexec_s1/` (`executor` selects the backend) |
| S2 planner | `learn/policies/planexec_s2/` (`planner` selects the backend; usually needs no training) |

Executor variants are distinguished by config rather than separate directories; split them out only when their dependencies cannot be installed together. At evaluation time, record the combination with `--system "planexec:s1=<variant>,s2=<backend>"`.

## Input/output conventions (RoboTwin, as measured on bench)

- Cameras: `head`, `left_wrist`, `right_wrist`, 240×320 RGB.
- State and actions: `left/right_joint_pos` (6 dims each) + `left/right_gripper` (1 dim each, 0 to 1, 1 is fully open); actions are absolute joint targets; there is no end-effector pose.
- Instruction: without S2, the task instruction; with S2, the latest subtask text, and a canvas-only instruction reuses the previous text.
