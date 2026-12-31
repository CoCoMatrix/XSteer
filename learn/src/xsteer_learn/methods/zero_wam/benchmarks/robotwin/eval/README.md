# RoboTwin evaluation

Use [the shared CLI](../../../evaluation/README.md) with a pinned upstream checkout in `ROBOTWIN_ROOT`. The release adapter targets the official Zero-WAM RoboTwin post-training model and its absolute action statistics. The original statistics are in [robotwin_icl.json](../../../core/repo/wan_va/assets/norm_stats/robotwin_icl.json). Verify the release and its weights independently before running.

Evaluation uses a 64-frame attention window and two-frame chunks at 16 controls per frame. Execute 16 actions initially and 32 per later chunk. Retain every fourth observation for history. Use the head, left wrist and right wrist views at 224 x 288. Sample demonstrations at 12 fps and 320 x 480. Each arm's predicted pose is relative to its measured initial pose. The motion planners execute these poses.

Each episode resets from its seed, as in the public RoboTwin suites. No layout files are needed.
