# platforms/

One directory per platform. To add a platform, copy [`_template/`](_template/); it is a complete example that passes the tests.

| Directory | Platform |
|---|---|
| [`robotwin/`](robotwin/README.md) | RoboTwin 2.0 (dual-arm), pinned RoboTwin, SAPIEN and Aloha AgileX |
| [`robodojo/`](robodojo/README.md) | RoboDojo (dual-arm ARX X5), Isaac Sim 5.1 |
| [`libero/`](libero/README.md) | LIBERO (single-arm); original LIBERO tasks for training demos, LIBERO for evaluation perturbations and candidate tasks |
| [`robocasa365/`](robocasa365/README.md) | RoboCasa365 reference platform: PandaOmron single-arm manipulation and mobile manipulation |
| [`robocasa_gr1/`](robocasa_gr1/README.md) | RoboCasa GR1 Tabletop: GR1 with two arms, waist and two Fourier dexterous hands |
| [`dexjoco/`](dexjoco/README.md) | DexJoCo (dexterous hands and dual-arm), MuJoCo |
| [`dexsuite/`](dexsuite/README.md) | DexSuite (Franka + UMI gripper / Allegro dexterous hand), single-arm, Genesis |
| [`maniskill3/`](maniskill3/README.md) | ManiSkill3 (Panda, single-arm tabletop), SAPIEN 3 |
| [`robolab/`](robolab/README.md) | RoboLab (DROID Franka, single-arm, parallel gripper), Isaac Lab |
| [`humanoiddojo/`](humanoiddojo/README.md) | HumanoidDojo (Unitree G1 + Dex3 three-finger / Wuji five-finger hand, GEAR-SONIC whole-body control), humanoid mobile manipulation |
| [`_template/`](_template/) | Minimal simulator-free example to copy for a new platform |

```
platforms/<platform>/
├── README.md       pinned versions, known pitfalls, object-side ground-truth tier
├── adapter.py      implements xsteer.platform.PlatformAdapter; all convention conversions happen here
├── predicates.py   success predicates: PREDICATES = {name: function}
├── variants/       test variants: variants/<track>/<split>.py, each file exports build() -> list[SuiteEntry]
├── env/            this platform's own environment (environment.yml or Dockerfile)
└── tests/          smoke tests: skipped automatically when the platform is not installed
```

After writing the variants, run `python scripts/build_suite.py --platform <platform>` to generate `suites/<platform>/dev.json`. For contract details see [`docs/specs/interfaces.md`](../docs/specs/interfaces.md) §3.1.
