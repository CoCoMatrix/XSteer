# RoboLab environment

- Upstream: [NVlabs/RoboLab](https://github.com/NVlabs/RoboLab) v0.3.3 (`dc33838`), Isaac Lab 2.2,
  Isaac Sim 5.0 (`uv sync --extra isaac50`), Python 3.11. Scene and object assets come through
  Git LFS (5.8 GB).
- `install.sh <dir>` clones and pins RoboLab, pulls the LFS assets, creates the uv environment
  and installs xsteer into it without dependencies.
- Isaac Sim needs `libGLU`, `libXt`, `libSM`, `libICE` and `libOpenGL` at runtime. Without
  `libGLU` the MDL material plugin segfaults while the renderer starts. On hosts without apt
  access, copy the five libraries from an Ubuntu 22.04 host into one directory and put it on
  `LD_LIBRARY_PATH`.
- Set `OMNI_KIT_ACCEPT_EULA=YES` for headless runs.

The checks in this repository ran on an RTX PRO 5000 (72 GB) with this install; an `env.sh`
that sets the EULA flag and the library path (`syslibs/`) and activates the venv is convenient,
with xsteer installed editable from the `XSteer` checkout.

Notes:
- Starting Isaac Sim takes about 1 min; building one scene about 10 s. The adapter keeps one
  env per scene file and rebuilds only when the scene changes.
- Generated RoboLab task files go to `$XSTEER_OUTPUT/robolab_tasks/`.
- PhysX reports a few cm/s of contact jitter in the velocity buffers of resting objects, so
  the reset check measures speed from pose displacement.
