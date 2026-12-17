# ManiSkill3 environment

`bash env/install.sh <install-dir>` clones ManiSkill at commit `62ff3a5`, creates a Python 3.12
venv with the CUDA 12.8 PyTorch, installs ManiSkill and this repository with the versions in
`runtime-freeze.txt`, and unpacks the YCB models. Then `source <install-dir>/activate.sh`.

- Rendering needs a Vulkan driver (`VK_ICD_FILENAMES`); physics runs on the CPU.
- `mplib==0.1.1`, the motion planner the experts use, crashes with numpy 2, hence numpy 1.26.
- Where huggingface.co is unreachable, set `HF_ENDPOINT` to a mirror before installing.

The checks in this repository ran on an RTX PRO 5000 (72 GB) with this install.
