# DexSuite environment

- Upstream: [anashoussaini/Dexsuite](https://github.com/anashoussaini/Dexsuite) at
  `b18fdf267708e4f3b671fc22272b270784495691` (DexSuite 0.1.1), Genesis `genesis-world==0.4.3`.
- Python 3.12, PyTorch 2.11.0 + CUDA 12.8 (needed on Blackwell GPUs).
- `install.sh <dir>` clones and pins DexSuite, creates `<dir>/venv` and installs xsteer into it.
  `runtime-freeze.txt` is the package set the checks below ran with.
- Rendering is headless through the NVIDIA EGL driver: set `PYOPENGL_PLATFORM=egl` and
  `PYGLET_HEADLESS=1` (the adapter sets both defaults); without the second, `import genesis`
  fails looking for libXrender.

The checks in this repository ran on an RTX PRO 5000 (72 GB) with this install.

Known issues:
- Genesis sometimes aborts a scene build with `CUDA_ERROR_ILLEGAL_ADDRESS` when one scene adds
  many (about 30) mesh assets; scenes here add at most 8. A new process recovers.
- Building a scene compiles kernels: the first build in a process takes about 20 s, later
  builds 5-10 s.
