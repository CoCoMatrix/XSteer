# Iterate Track Spec

> The system gets a second attempt (B) at a task and may use its own first attempt (A):
> observations, actions, tool replies, feedback and outcome. Model weights stay fixed. The
> question is whether the system improves from its own interaction, not from new training.

## Roster

`xsteer/tracks/iterate_roster.json` freezes 140 instances: 28 tasks with five instances each, on
two platforms.

| Platform | Suite | Tasks |
|---|---|---|
| RoboTwin | `iterate` track of `suites/robotwin/v1.0.json` | 15 (`RT-E-*`, `RT-P-*`, `RT-N-*`) |
| RoboCasa365 | `iterate` track of `suites/robocasa365/v1.0.json` | 13 (`RC-E-*`, `RC-P-*`, `robocasa365-native-*`) |

Categories: **E** stresses physical execution, **P** needs a strategy or an operation order,
**N** uses the platform's native goals unchanged. Entries use `track: iterate`, `split: retry`
and an `iterate` config (`max_attempts`, `protocol`).

## Protocol

1. **A**: one ordinary attempt. Its public record (observations, commands, tool replies, images,
   final outcome) is archived outside the model workspace.
2. **B start**: one frozen, resampled layout per instance. The task's core condition carries
   over; the layout changes, so B cannot be solved by replaying A. Every B branch of an instance
   starts from the same physical state and camera images (`--check-reset` verifies this).
3. **B branches** (memory modes):
   - `short`: the conversation is rebuilt every 5 operations, keeping the last 5;
   - `full`: one continuous conversation for B;
   - `cross_attempt`: `full` plus read access to A's record and its real outcome.
4. Robot operations, simulator steps and information calls have separate budgets, read from the
   roster row. Looking at images, reading state and reading history do not use robot budget.
5. Scoring is the platform's final success after the episode ends (`final_success`).

## Metrics

- Success rate per mode, and the first-attempt rate (`SR1`, from A).
- Paired gains between modes on the same instances, with task-cluster intervals.
- Conditional cost (simulated seconds, commands, tokens) on pairs both modes solved.

## Running

Install the [RoboTwin](../../platforms/robotwin/README.md) or
[RoboCasa365](../../platforms/robocasa365/README.md) environment and this checkout
(`python -m pip install -e .`) in it. The robot-facing shell needs Linux user and mount
namespaces, util-linux, libcap, jq and ImageMagick. The reference agent is the official Codex CLI
at the version pinned in the roster:

```bash
npm install -g @openai/codex@0.172.0 && codex login
python scripts/iterate.py --list
python scripts/iterate.py --platform robotwin --preflight                 # adapters and suites load
python scripts/iterate.py --instance RT-E-G__100 --inputs iterate-inputs --check-reset
python scripts/iterate.py --instance RT-E-G__100 --inputs iterate-inputs --mode paired
python scripts/iterate.py --platform robocasa365 --inputs iterate-inputs --mode paired \
    --python /path/to/robocasa/bin/python
```

`--mode A` collects a fresh first attempt; `paired` runs the three B modes from the archived (or
freshly collected) A in the same output directory. Finished episodes are checked against the
roster on resume. Instances are independent and can run in parallel.

### Inputs

B starts from a frozen state, so a run needs the evaluator inputs, kept outside the model
workspace:

```text
iterate-inputs/
  RT-E-G__100/case.json                 frozen B start
  RT-E-G__100/A/{agent,commands,replay,videos}/
  RC-P-Storage__0/cameras/s00000_start_*.jpg
  assets/{kitchen,placement,native,storage,spout}/   RoboCasa365 demonstration-derived states
  assets/origin_proofs/                               RoboCasa365 native starts
```

`scripts/iterate.py` points the RoboCasa365 tasks at `assets/<profile>/`
(`XSTEER_ITERATE_ASSETS`) and `assets/origin_proofs/` (`XSTEER_ITERATE_PROOFS`). Request the
inputs from the maintainers; `scripts/iterate_inputs.py` builds this layout from the original
archive.

## Reference implementation

The reference system is a frontier coding agent driving the robot directly through the Bench
robot server (`xsteer/agents/`); CLI, model and effort are pinned in the roster. Learned S1/S2
systems use the same entries through `learn/` (`run_iterate`, [learn/docs/iterate.md](../../learn/docs/iterate.md)),
with the record of the failed attempt passed as task context. Task cards:
[docs/task_cards/iterate.md](../task_cards/iterate.md).
