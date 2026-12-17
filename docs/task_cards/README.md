# Task Cards

Confirmed Instruct task cards are maintained separately for each simulation platform. Each platform has its own Markdown document and images, which can be previewed directly on GitHub.

| Platform | Document | Task cards | Original Instruct entries |
|---|---|---:|---:|
| RoboDojo | [View task cards](robodojo.md) | 27 | 44 |
| RoboTwin 2.0 | [View task cards](robotwin.md) | 25 | 43 |
| RoboCasa365 | [View task cards](robocasa365.md) | 26 | 47 |
| RoboCasa GR1 Tabletop | [View task cards](robocasa_gr1.md) | 36 | 60 |
| LIBERO | [View task cards](libero.md) | 30 | 53 |

**Iterate**: [View task cards](iterate.md): 28 tasks (15 RoboTwin 2.0, 13 RoboCasa365), five frozen instances each.

Cards are organized by unique Env ID. Each card describes the original benchmark parent task, one representative Instruct, the success criteria, and the design rationale; Motion cards also explain how the required motion changes. Each card shows only one representative instruction; the full A/B data remains in each platform's suite.

RoboCasa365 currently includes only the tasks marked `accepted` on main; 5 Novel candidate tasks will be added after acceptance. Images on each platform come from existing review or check records; see the notes in each card for their source and scope.

After review of a further platform is complete, add `<platform>.md` to this directory, put its images in `../assets/task_cards/<platform>/`, and add it to the table above.
