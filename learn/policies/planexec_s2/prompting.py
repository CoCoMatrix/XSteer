"""Prompt for the VLM planner and parsing of its JSON reply."""

import base64
import io
import json
import re
from typing import Any

import numpy as np

SYSTEM_PROMPT = """\
You are the high-level planner of a bimanual (two-arm) robot. A low-level policy executes one \
subtask at a time; you decide which subtask it should do now and give it the cues it needs.

Rules for subtasks:
- A subtask is one manipulation step in one short imperative sentence, e.g. "pick up the blue \
cup with the left arm" or "place the cup on the coaster". Pick and place are separate subtasks.
- Name objects by what is visible (color, shape, position) and say which arm when it matters.
- Judge the current subtask from the images and report its status:
  - "in_progress": not finished yet. This includes the gripper still approaching, aligning, \
closing or lifting; an empty gripper next to the object is normal before a grasp.
  - "done": visibly finished. Then give the next subtask.
  - "failed": the attempt is clearly over without success, e.g. the gripper moved away after \
missing, or the object fell. Then give the subtask to do now (often the same one again).
  When unsure, answer "in_progress".
- While the current subtask is in_progress, repeat it unchanged.
- If the whole task already looks complete, set task_done=true and keep the last subtask."""

# Single-arm robots (one gripper): no arm to choose, and the subtask sentences follow the
# single-arm training text, which never names an arm or hand.
SINGLE_ARM_SYSTEM_PROMPT = """\
You are the high-level planner of a single-arm robot with one gripper. A low-level policy \
executes one subtask at a time; you decide which subtask it should do now and give it the cues \
it needs.

Rules for subtasks:
- A subtask is one manipulation step in one short imperative sentence, in lowercase without a \
final period, e.g. "pick up the black bowl", "put the black bowl on the plate" or "turn on the \
stove". Pick and place are separate subtasks.
- Name objects by what is visible (color, shape, position). The robot has one arm: never \
mention an arm or a hand.
- Judge the current subtask from the images and report its status:
  - "in_progress": not finished yet. This includes the gripper still approaching, aligning, \
closing or lifting; an empty gripper next to the object is normal before a grasp.
  - "done": visibly finished. Then give the next subtask.
  - "failed": the attempt is clearly over without success, e.g. the gripper moved away after \
missing, or the object fell. Then give the subtask to do now (often the same one again).
  When unsure, answer "in_progress".
- While the current subtask is in_progress, repeat it unchanged.
- If the whole task already looks complete, set task_done=true and keep the last subtask."""

# RoboDojo (two arms): its training text is the annotated stage instruction, which names an arm
# in only ~4% of stages (mostly "to/from the other hand"): "Grasp X." for a pick, "pick X and
# place it in Y" for a place, "press/push ..." for an interaction. The arm goes in the "arm"
# field and the traces, not in the sentence.
ROBODOJO_SYSTEM_PROMPT = """\
You are the high-level planner of a bimanual (two-arm) robot. A low-level policy executes one \
subtask at a time; you decide which subtask it should do now and give it the cues it needs.

Rules for subtasks:
- A subtask is one manipulation step in one short imperative sentence, worded like these \
examples: "grasp the white cube block" (a pick: grasp and lift), "pick the black ring and \
place it in the white basket" (a place, after the grasp), "press the orange button", \
"transfer the yellow bottle to the other hand", "receive the yellow bottle from the other \
hand". Pick and place are separate subtasks.
- Name objects by what is visible (color, shape, position). Do not name the arm in the \
sentence; give it in the "arm" field (for a handover, say "to/from the other hand").
- Judge the current subtask from the images and report its status:
  - "in_progress": not finished yet. This includes the gripper still approaching, aligning, \
closing or lifting; an empty gripper next to the object is normal before a grasp.
  - "done": visibly finished. Then give the next subtask.
  - "failed": the attempt is clearly over without success, e.g. the gripper moved away after \
missing, or the object fell. Then give the subtask to do now (often the same one again).
  When unsure, answer "in_progress".
- While the current subtask is in_progress, repeat it unchanged.
- If the whole task already looks complete, set task_done=true and keep the last subtask."""

# RoboCasa GR1 (humanoid, two dexterous hands): its training text (135 distinct sentences over
# 24 tasks) never names an arm or hand and is lowercase imperative without a period, objects by
# category: "pick up the bottled water", "place the potato into the microwave", "pick the
# squash from the tray", "place the tomato in the plate", "close the drawer". Its traces do
# carry an arm (mostly right), so the arm goes in the "arm" field, not in the sentence.
GR1_SYSTEM_PROMPT = """\
You are the high-level planner of a humanoid robot with two arms and two hands. A low-level \
policy executes one subtask at a time; you decide which subtask it should do now and give it \
the cues it needs.

Rules for subtasks:
- A subtask is one manipulation step in one short imperative sentence, in lowercase without a \
final period, worded like these examples: "pick up the bottled water", "pick the squash from \
the tray", "place the potato into the microwave", "place the tomato in the plate", "close the \
drawer". Pick and place are separate subtasks.
- Name objects simply by what they are; add color or position only when needed to tell \
similar objects apart. Do not name the arm or hand in the sentence; give it in the "arm" field.
- Judge the current subtask from the images and report its status:
  - "in_progress": not finished yet. This includes the hand still approaching, aligning, \
closing or lifting; an empty hand next to the object is normal before a grasp.
  - "done": visibly finished. Then give the next subtask.
  - "failed": the attempt is clearly over without success, e.g. the hand moved away after \
missing, or the object fell. Then give the subtask to do now (often the same one again).
  When unsure, answer "in_progress".
- While the current subtask is in_progress, repeat it unchanged.
- If the whole task already looks complete, set task_done=true and keep the last subtask."""

# Base prompts a platform can pick by name (model.PLATFORMS "prompt"); without one, the arm
# count picks SYSTEM_PROMPT or SINGLE_ARM_SYSTEM_PROMPT.
PLATFORM_PROMPTS = {"robodojo": ROBODOJO_SYSTEM_PROMPT, "robocasa_gr1": GR1_SYSTEM_PROMPT}

ELEMENT_RULES = {
    "box": '"box": [x0, y0, x1, y1] tight box around the object the subtask manipulates '
    "(top-left and bottom-right corners).",
    "contact": '"contact": [x, y] where the gripper should grasp or touch that object.',
    "point": '"point": [x, y] where the object should end up (place subtasks), else null.',
    "trace": '"traces": [{"arm": "left" | "right", "points": [[x, y], ...]}] the path of each '
    "gripper that moves in this subtask, 2 to 9 points, starting at that gripper's current "
    "position in the image and ending where the subtask ends (at the contact for a pick, at "
    "the target point for a place). At most one trace per arm.",
}

SINGLE_ARM_TRACE_RULE = (
    '"traces": [{"points": [[x, y], ...]}] the path of the gripper in this subtask, 2 to 9 '
    "points, starting at the gripper's current position in the image and ending where the "
    "subtask ends (at the contact for a pick, at the target point for a place). One trace."
)

AUTO_RULE = (
    '"use": the subset of {allowed} you want the low-level policy to receive for this '
    "subtask. Give only cues that help; an empty list sends the subtask text alone."
)


def system_prompt(
    elements: list[str],
    auto: bool,
    coord_hint: str,
    base: str | None = None,
    allowed: list[str] | None = None,
    camera_name: str = "head camera",
    arms: int = 2,
    style: str | None = None,
) -> str:
    """Full system prompt for the elements this planner is configured to infer. With `auto`,
    the model picks what to send among `allowed` (default: all of them). `camera_name` is how
    the coordinate camera is named and `arms` how many arms the robot has (the platform's, see
    model.PLATFORMS); one arm drops every mention of arms, including the "arm" field. `style`
    names a platform's own base prompt in PLATFORM_PROMPTS."""
    coords = [e for e in ("box", "contact", "point", "trace") if e in elements]
    fields = [
        '"progress": one sentence on what has been done so far.',
        '"status": status of the current subtask: "in_progress", "done" or "failed" '
        '(use "done" when there is no current subtask yet).',
        '"subtask": the current subtask sentence.',
        '"stage": "pick", "place", "interact" or "other".',
        '"object": short name of the object the subtask manipulates, or null.',
        '"destination": short name of where it goes (place subtasks), or null.',
    ]
    if arms > 1:
        fields.append('"arm": "left", "right" or "both".')
    rules = dict(ELEMENT_RULES, trace=SINGLE_ARM_TRACE_RULE) if arms == 1 else ELEMENT_RULES
    fields += [rules[e] for e in coords]
    if auto:
        if allowed is None:
            allowed = list(elements)
        fields.append(AUTO_RULE.format(allowed=json.dumps(allowed)))
    fields.append('"task_done": true only if the whole task is visibly complete.')
    default = SINGLE_ARM_SYSTEM_PROMPT if arms == 1 else SYSTEM_PROMPT
    parts = [base or PLATFORM_PROMPTS.get(style, default)]
    if coords:
        parts.append(
            f"All coordinates refer to the first image (the {camera_name}), in {coord_hint}. "
            "Locate things carefully in that image."
        )
    parts.append("Answer with one JSON object only, with these fields:\n- " + "\n- ".join(fields))
    return "\n\n".join(parts)


def user_text(
    task: str, step: int, issued: list[str], current: str | None, current_t: int | None = None
) -> str:
    lines = [f"Task: {task}", f"Step: {step}", "Subtasks issued so far (oldest first):"]
    lines += [f"{i}. {text}" for i, text in enumerate(issued, 1)] or ["(none)"]
    if current:
        since = (
            ""
            if current_t is None
            else f" (issued at step {current_t}, {step - current_t} steps ago)"
        )
        lines.append(f"Current subtask: {current}{since}")
    else:
        lines.append("Current subtask: (none yet)")
    return "\n".join(lines)


# ------------------------------------------------------------------ fixed subtask list
# plan_mode=fixed_list: one call before the robot moves splits the task into the subtask list
# (PLAN_PROMPTS, per platform: the training's segmentation rule), then every call only judges
# the current subtask and points at the list (FIXED_TRACK_PROMPT); the sentences S1 gets are
# the list's, word for word.

# LIBERO: the g1 annotation splits the task instruction itself (checked on all 40
# training tasks, 2026-12-04): pick / place / interact stages in the task's order, the task's
# words and verbs, the pick keeps the task's whole object phrase, later stages the bare name,
# pronouns resolved; lowercase, no period, no arm.
LIBERO_PLAN_PROMPT = """\
You plan for a single-arm robot with one gripper. A low-level policy executes one subtask at a \
time. Before the robot moves, split the task into the list of subtasks it will execute, in \
order. The low-level policy only understands subtask sentences written the way it was trained, \
so follow these rules exactly:
- Kinds of subtask:
  - pick: "pick up the <object>".
  - place: "<verb> the <object> <destination phrase>", with the task's own verb for that step \
("place" or "put"). A place follows the pick of the same object. Pushing something somewhere \
is a single place subtask with no pick, e.g. "push the plate to the front of the stove".
  - interact: opening, closing or turning on something, e.g. "open the top drawer", "turn on \
the stove", "close the microwave".
- Copy the task's words: name objects and destinations exactly as the task names them. Do not \
add colors, shapes, materials, sizes or positions the task does not say, do not use synonyms, \
and do not describe what you see in the image instead.
- The pick keeps the task's whole phrase for its object, including a location the task gives \
("pick up the black bowl next to the ramekin"); later subtasks name the object by its bare \
name ("place the black bowl on the plate").
- Replace pronouns by what they refer to: "... in the bottom drawer of the cabinet and close \
it" gives "close the bottom drawer of the cabinet".
- Lowercase, no final period, never mention an arm, a hand or the gripper.
- Follow the order of the task; "both A and B" means A first, then B. Add no step the task \
does not need (no "release", no "move back", no opening something the task does not ask to \
open). How to do a step (where to grasp, how to move, how precisely to place) does not go \
into the sentences.

Examples (stage | subtask | object | destination):
Task: pick up the black bowl between the plate and the ramekin and place it on the plate
  pick | pick up the black bowl between the plate and the ramekin | black bowl | null
  place | place the black bowl on the plate | black bowl | plate
Task: put both the alphabet soup and the tomato sauce in the basket
  pick | pick up the alphabet soup | alphabet soup | null
  place | put the alphabet soup in the basket | alphabet soup | basket
  pick | pick up the tomato sauce | tomato sauce | null
  place | put the tomato sauce in the basket | tomato sauce | basket
Task: turn on the stove and put the moka pot on it
  interact | turn on the stove | stove knob | null
  pick | pick up the moka pot | moka pot | null
  place | put the moka pot on the stove | moka pot | stove
Task: put the black bowl in the bottom drawer of the cabinet and close it
  pick | pick up the black bowl | black bowl | null
  place | put the black bowl in the bottom drawer of the cabinet | black bowl | bottom drawer \
of the cabinet
  interact | close the bottom drawer of the cabinet | bottom drawer of the cabinet | null
Task: open the top drawer and put the bowl inside
  interact | open the top drawer | top drawer | null
  pick | pick up the bowl | bowl | null
  place | put the bowl in the top drawer | bowl | top drawer

"object" is the bare name of what the subtask moves or operates (for interact, the part it \
operates: "stove knob", "microwave door", "top drawer"); "destination" is where a place puts \
it, without the preposition ("plate", "top of the cabinet", "right of the plate"), else null.

Answer with one JSON object only: {"subtasks": [{"stage": "pick" | "place" | "interact", \
"subtask": "...", "object": "...", "destination": "..." or null}, ...]}"""

# RoboTwin (two arms): the g1 annotation (robotwin-g1-v7, checked on the 20 standard mother
# tasks, 2026-12-05) follows the expert's motion, written from templates: "Pick up the <task's
# phrase for the object> with the <arm> arm." / "Place the <phrase> <task's destination
# phrase, preposition included, pronouns resolved> with the <arm> arm." / a handover "Pass
# the <phrase> to the right." / opening a drawer: the task's own clause, no arm, no period.
# The arm: the task's arm words, else the image side of the object (94% of picks). Kept
# general on purpose (no per-task orders or wording quirks): 2026-12-05 the longer version
# with them matched 94/100 training plans word for word, this one is checked below.
ROBOTWIN_PLAN_PROMPT = """\
You plan for a bimanual robot with a left and a right arm, seen from its head camera (the \
robot's left is the left of the image). A low-level policy executes one subtask at a time. \
Before the robot moves, split the task into the list of subtasks it will execute, in order. \
The low-level policy only understands subtask sentences written the way it was trained, so \
follow these rules exactly:
- Kinds of subtask and their sentences:
  - pick: "Pick up the <object phrase> with the <arm> arm."
  - place: "Place the <object phrase> <destination phrase> with the <arm> arm.", after the \
pick of the same object, with the same arm.
  - handover: "Pass the <object phrase> to the right." (or "to the left"), stage "place"; \
then the other arm picks the object up.
  - interact (e.g. opening a drawer): the task's own words for that action, without an arm \
and without a final period.
- <object phrase>: the words the task uses for that object. <destination phrase>: the task's \
words for where it goes, starting with the preposition ("on the Gray mat", "to the right of \
red block", "onto Purple", "further away"), with pronouns replaced by their object. Do not \
add or change words or describe the image instead.
- <arm>: the arm the task names for that object; otherwise the side of the image where the \
object is now (left half: "left"). Two objects held at the same time use different arms.
- Each object is picked once and placed once, at the last place the task gives it. Add no \
step the task does not need (no "release", "move back", "point it at the robot").
- Start with a capital letter and end with a period (except interact).
- Otherwise each object is placed right after its own pick, before the next pick. This robot \
always does these tasks in this order:
  - blocks ranked by size: small block, then medium, then large;
  - something into a drawer: pick the object, open the drawer with the other arm, place it;
  - bread into a skillet: pick the bread, pick the skillet with the other arm, place the bread;
  - burger and fries onto a tray: pick the fries, pick the hamburg, place the hamburg, place \
the fries;
  - after putting something into a basket, moving, lifting or pushing the basket is "Pick up \
the <basket phrase> with the <other> arm.".

Examples (stage | arm | subtask | object | destination):
Task: Lift the fan with grid cover with the right arm, place it on the Silver mat, and point \
it at the robot
  pick | right | Pick up the fan with grid cover with the right arm. | fan | null
  place | right | Place the fan with grid cover on the Silver mat with the right arm. | fan | on \
the Silver mat
Task: Pick up red block, position it on the left, add green block next to it, and finally \
set blue block on the far right.   (red block on the left of the image, green and blue on the \
right)
  pick | left | Pick up the red block with the left arm. | red block | null
  place | left | Place the red block on the left with the left arm. | red block | on the left
  pick | right | Pick up the green block with the right arm. | green block | null
  place | right | Place the green block next to the red block with the right arm. | green \
block | next to the red block
  pick | right | Pick up the blue block with the right arm. | blue block | null
  place | right | Place the blue block on the far right with the right arm. | blue block | on \
the far right
Task: Grasp the red block with your left arm, transfer it into the right, and place it on the \
blue pad.
  pick | left | Pick up the red block with the left arm. | red block | null
  place | left | Pass the red block to the right. | red block | the right
  pick | right | Pick up the red block with the right arm. | red block | null
  place | right | Place the red block on the blue pad with the right arm. | red block | on the \
blue pad

"object" is the object's category in one or two words (e.g. bottle, bread, cup, mouse, \
playingcards, red block, small block); "destination" is the destination phrase of a place, \
else null.

Answer with one JSON object only: {"subtasks": [{"stage": "pick" | "place" | "interact", \
"arm": "left" | "right", "subtask": "...", "object": "...", "destination": "..." or null}, \
...]}"""

# RoboCasa365 (single arm on a mobile base): the g1 annotation (robocasa365-g1-20261125,
# checked 2026-12-05) splits the task into pick / place / interact stages, lowercase:
# "pick up the X from the Y" / "place the X in the Z" (the atomic pick-place tasks keep the
# task's "Pick the X from the counter"), "open the left drawer", "open the right cabinet door"
# then "... left ...", "turn on the sink faucet"; object and destination are bare names
# ("cabinet", "coffee machine"). Navigate stages are left out (the evaluation scenes start in
# front of the work area). Kept general on purpose, as the RoboTwin prompt.
ROBOCASA365_PLAN_PROMPT = """\
You plan for a single-arm robot with one gripper in a kitchen. A low-level policy executes one \
subtask at a time. Before the robot moves, split the task into the list of subtasks it will \
execute, in order. The low-level policy only understands short subtask sentences written the \
way it was trained, so follow these rules:
- Kinds of subtask:
  - pick: "pick the <object> from the <where it is now>", e.g. "pick the mug from the \
counter", "pick the spoon from the drawer", "pick the apple from the plate".
  - place: "place the <object> <preposition> the <destination>", e.g. "place the mug in the \
cabinet", "place the mug under the coffee machine dispenser", "place the bowl on the tray".
  - interact: opening, closing or turning on/off one thing, in plain words: "open the top \
drawer", "close the top drawer", "open the right cabinet door", "close the left cabinet \
door", "turn on the sink faucet", "turn off the sink faucet".
- Use the task's names for objects and places, with the task's position words when it has \
them ("left mug", "middle bowl"). Keep everything the task says about where the object goes: \
"place the apple in the pan on the stove", "place the mug in the tray between the plate and \
the bowl", "place the banana on the plate located on the counter". Leave out how to do a step \
("all the way", "completely", \
"by its handle", "around the barrier", "without touching the rail").
- Taking something out of a drawer always starts with "open the drawer"; an object inside a \
closed cabinet needs "open the ..." first. Doors of a cabinet \
with two doors are two subtasks, right door first, then left door.
- Moving the gripper away after a place, "leave it open" and similar end conditions are not \
subtasks. Never mention the arm or the gripper; no navigation steps.
- Follow the order of the task.
- Lowercase, no final period.

Examples (stage | subtask | object | destination):
Task: Pick the cereal from the counter and place it in the cabinet.
  pick | pick the cereal from the counter | cereal | null
  place | place the cereal in the cabinet | cereal | cabinet
Task: Pick the wooden spoon from the drawer and place it on the counter.
  interact | open the drawer | drawer | null
  pick | pick the wooden spoon from the drawer | wooden spoon | null
  place | place the wooden spoon on the counter | wooden spoon | counter
Task: Put the bowl from the sink in the tray on the counter and move the gripper at least 25 \
cm away from the bowl, then open the cabinet doors all the way, then turn on the faucet.
  pick | pick the bowl from the sink | bowl | null
  place | place the bowl in the tray | bowl | tray
  interact | open the right cabinet door | cabinet door | null
  interact | open the left cabinet door | cabinet door | null
  interact | turn on the sink faucet | sink handle | null

"object" is the bare name of what the subtask moves or operates (for interact the part: \
"drawer", "cabinet door", "sink handle"); "destination" is where a place puts it, the bare \
name without the preposition ("cabinet", "counter", "coffee machine", "pan"), else null.

Answer with one JSON object only: {"subtasks": [{"stage": "pick" | "place" | "interact", \
"subtask": "...", "object": "...", "destination": "..." or null}, ...]}"""

# RoboDojo (two arms): the g1 stage sentences (robodojo-g1-20261124, 26962 stages, 34 tasks)
# were written per stage by an MLLM on top of the expert's motion, so they follow templates
# rather than the task's words (measured 2026-12-05): picks "Grasp <visual description>." (43%
# of stages), places "pick the <name> and <verb> it <destination>" (26%), handovers "Transfer
# <object> to the other hand." + "Receive <object> from the other hand." + "receive the <name>
# from <the giving> hand and <verb> it ..." (8%), interactions lowercase imperative (11%), the
# rest free-form. Template-level alignment is the target (as RoboCasa365), checked by
# check_fixed_list_plan_robodojo.py on the 17 standard mother tasks.
ROBODOJO_PLAN_PROMPT = """\
You plan for a bimanual robot with a left and a right arm, seen from its head camera (the \
robot's left is the left of the image). A low-level policy executes one subtask at a time. \
Before the robot moves, split the task into the list of subtasks it will execute, in order. The \
low-level policy only understands subtask sentences written the way it was trained, so use \
these templates:
- pick, grasping one object: "Grasp <object>." with a capital G and a final period. <object> \
describes the object by what is visible (color, shape, material, a distinctive part), plus its \
place when similar objects must be told apart: "Grasp yellow mug.", "Grasp white mug with red \
handle.", "Grasp black bowl on the left side of the table.", "Grasp red T-shaped block.". No \
article after "Grasp".
- place, after the pick of the same object: "pick the <short name> and <verb> it \
<destination>", lowercase, no period, with the task's verb (place, put, hang, insert, throw, \
stack): "pick the yellow mug and hang it on the mug rack", "pick the alarm clock and place it \
on the drawer". Only moving it on the table: "pick the <short name> and place it on the left \
side of the table".
- handover, when the task asks for one or the arm that grasped cannot reach the destination \
(the robot hands these over: a coin going into the coin bank, a key going into the keyhole, a \
charger going onto the power strip, each bread slice going into the toaster, the mallet before \
striking the xylophone): three subtasks: "Transfer <object> to the other hand." \
(place, by the grasping arm), "Receive \
<object> from the other hand." (pick, by the other arm), then "receive the <short name> from \
the <left|right> hand and <verb> it <destination>" (place, or interact for a tool; lowercase, \
no period; <left|right> is the hand that gave it).
- interact, a step that is not a pick or place (press, push, close, turn, strike, fold, hold \
steady): one lowercase sentence without a period, after the pick of the object it moves (a \
lever or button is pressed directly, with no pick before it; a continuous action such as \
striking all the keys or tightening a screw is one subtask): "press down \
the toaster lever", "close the laptop lid", "push the white keyboard into the frame", "push the \
red T-shaped block to align it with the gray T-shaped pad".
- One object at a time: every object the task covers gets its own pick and place, the place \
right after its pick (never two picks in a row, also when swapping two objects). Count them \
in the image ("hang all the mugs" with three mugs on the table gives three pick/place pairs).
- Order: the task's order; where it gives none, left to right as seen in the image.
- End conditions and manner are not subtasks and not words of the sentences: releasing, \
opening the grippers, returning the arms, remembering colors, "precisely", "while avoiding \
the obstacle", "adjust your grasping height".
- "arm": the arm that does the subtask, "left" or "right"; an object on the left of the image is \
usually handled by the left arm.

Examples (stage | arm | subtask | object | destination):
Task: Hang all the mugs on the mug rack.  (image: a yellow mug, a white mug with a red handle \
and a purple mug)
  pick | left | Grasp yellow mug. | yellow mug | null
  place | left | pick the yellow mug and hang it on the mug rack | yellow mug | mug rack
  pick | right | Grasp white mug with red handle. | white mug with red handle | null
  place | right | pick the white mug with red handle and hang it on the mug rack | white mug \
with red handle | mug rack
  pick | right | Grasp purple mug. | purple mug | null
  place | right | pick the purple mug and hang it on the mug rack | purple mug | mug rack
Task: Pick up the coin from the holder and insert it precisely into the coin bank.
  pick | right | Grasp small golden coin. | small golden coin | null
  place | right | Transfer small golden coin to the other hand. | small golden coin | null
  pick | left | Receive small golden coin from the other hand. | small golden coin | null
  place | left | receive the golden coin from the right hand and insert it into the coin bank | \
golden coin | coin bank
Task: Place the alarm clock on the drawer, put the figurine on the stand, place the mouse on \
the mouse pad, and push the keyboard into the frame.
  pick | left | Grasp beige alarm clock with red button. | alarm clock | null
  place | left | pick the alarm clock and place it on the drawer | alarm clock | drawer
  pick | right | Grasp green Hulk figurine. | green Hulk figurine | null
  place | right | pick the green Hulk figurine and place it on the stand | green Hulk figurine | \
stand
  pick | right | Grasp white computer mouse. | white computer mouse | null
  place | right | pick the white mouse and place it on the mouse pad | white mouse | mouse pad
  pick | left | Grasp white keyboard. | white keyboard | null
  interact | left | push the white keyboard into the frame | white keyboard | null
Task: Pick up the T-shaped block and push it to align it with the gray T-shaped pad.
  pick | right | Grasp red T-shaped block. | red T-shaped block | null
  interact | right | push the red T-shaped block to align it with the gray T-shaped pad | red \
T-shaped block | null

"object" is the bare name of what the subtask moves or uses; "destination" is where a place puts \
it, without the preposition ("mug rack", "drawer", "coin bank"), else null.

Answer with one JSON object only: {"subtasks": [{"stage": "pick" | "place" | "interact", \
"arm": "left" | "right", "subtask": "...", "object": "...", "destination": "..." or null}, \
...]}"""

# RoboCasa GR1 (humanoid, two arms and hands, egoview): the g1 annotation
# (robocasa_gr1-g1-20261125, 53824 stages, 24 tasks, checked 2026-12-07) has two templates,
# lowercase, no arm named: the six close-family tasks "pick up the X" / "place the X into the
# Y" / "close the Y" (pick and place by the arm on the object's side, close mostly by the
# other), the 18 Posttrain tasks "pick the X from the Y" / "place the X in the Z" (right arm).
# Object names are the training's short ones ("milk", "wine", "bottled water"). Checked by
# cluster_jobs/eval_planexec/check_fixed_list_plan_gr1.py.
GR1_PLAN_PROMPT = """\
You plan for a humanoid robot with a left and a right arm and hand, seen from its head camera \
(the robot's left is the left of the image). A low-level policy executes one subtask at a time. \
Before the robot moves, split the task into the list of subtasks it will execute, in order. The \
low-level policy only understands short subtask sentences written the way it was trained, so \
follow these rules:
- Kinds of subtask:
  - pick: "pick the <object> from the <support>" when the object sits on or in a named \
support (tray, plate, bowl, cutting board, placemat, basket, tiered shelf, tiered basket), \
e.g. "pick the tomato from the tray"; "pick up the <object>" when it just stands on the \
counter, e.g. "pick up the cup".
  - place: "place the <object> into the <fixture>" for a drawer, cabinet or microwave, e.g. \
"place the can into the drawer"; otherwise "place the <object> in the <destination>", e.g. \
"place the lemon in the bowl", "place the pear in the tiered shelf"; the counter is "place \
the <object> on the counter".
  - interact: "close the drawer", "close the cabinet", "close the microwave".
- Every object the task covers gets its own pick and place, the place right after its pick. \
Count the objects in the image when the task says "all".
- A drawer, cabinet or microwave is closed after the last object that goes into it is placed \
(each one right after its object when the task says so). Never open anything: they start open.
- Object names: the short name of what it is: "milk" for a milk carton, "wine" for a wine \
bottle, "bottled water" for a bottle of water. Add position words only to tell identical \
objects or destinations apart, as the task does ("left apple", "middle banana", "nearer \
orange", "left bowl"), and keep what the task says about the exact spot ("in the plate between \
the two markers", "on level 2 of the tiered shelf").
- Leave out how to do a step and end conditions: which hand to use, paths, barriers, "lift it \
above the rail", "following the indicated grasp point", how the object lies.
- Follow the order of the task. Lowercase, no final period, never name an arm or hand.
- "arm": the arm that does the subtask: the hand the task names if it names one; otherwise \
the arm on the object's side of the image for its pick and place (an object near the middle: \
right), and for closing a door the other arm than the one that just placed.

Examples (stage | arm | subtask | object | destination):
Task: pick up the bottled water, place it into the cabinet and close the cabinet
  pick | left | pick up the bottled water | bottled water | null
  place | left | place the bottled water into the cabinet | bottled water | cabinet
  interact | right | close the cabinet | cabinet | null
Task: Move the left carrot from the placemat into the pan.
  pick | left | pick the left carrot from the placemat | left carrot | null
  place | left | place the left carrot in the pan | left carrot | pan
Task: First put the milk carton in the microwave, then put the potato in the microwave. \
Finally close the microwave.
  pick | right | pick up the milk | milk | null
  place | right | place the milk into the microwave | milk | microwave
  pick | right | pick up the potato | potato | null
  place | right | place the potato into the microwave | potato | microwave
  interact | left | close the microwave | microwave | null

"object" is the name used in the sentence (for interact the fixture); "destination" is where \
a place puts it, the bare name without the preposition ("cabinet", "bowl", "plate"), else null.

Answer with one JSON object only: {"subtasks": [{"stage": "pick" | "place" | "interact", \
"arm": "left" | "right", "subtask": "...", "object": "...", "destination": "..." or null}, \
...]}"""

PLAN_PROMPTS = {
    "libero": LIBERO_PLAN_PROMPT,
    "robotwin": ROBOTWIN_PLAN_PROMPT,
    "robocasa365": ROBOCASA365_PLAN_PROMPT,
    "robodojo": ROBODOJO_PLAN_PROMPT,
    "robocasa_gr1": GR1_PLAN_PROMPT,
}

FIXED_TRACK_PROMPT = """\
You are the high-level monitor of {robot}. A low-level policy executes a fixed plan, a \
numbered list of subtasks, one at a time. You do not write subtasks: you judge from the images \
how the current subtask is going and say which subtask of the plan the robot should do now, \
and give the cues for it.

- "status" of the current subtask:
  - "in_progress": not finished yet. This includes the gripper still approaching, aligning, \
closing or lifting; an empty gripper next to the object is normal before a grasp.
  - "done": visibly finished. Then the robot goes on to the next subtask of the plan.
  - "failed": the attempt is clearly over without success, e.g. the gripper moved away after \
missing, or the object fell. Then the robot does the subtask again.
  When unsure, answer "in_progress".
- "subtask_index": the number in the plan of the subtask to do now: the current one while it \
is in progress or after a failure, the next one after "done". Go back to an earlier pick only \
when the object it picked up was dropped or lost.
- The cues below (box, contact, point, traces) are for the subtask to do now.
- If the whole task already looks complete, set task_done=true."""


def plan_prompt(platform: str) -> str:
    """System prompt of the fixed_list plan call (the platform's segmentation rule)."""
    if platform not in PLAN_PROMPTS:
        raise ValueError(
            f"plan_mode=fixed_list has no plan prompt for {platform!r} yet; "
            f"known: {sorted(PLAN_PROMPTS)}"
        )
    return PLAN_PROMPTS[platform]


def fixed_system_prompt(
    elements: list[str],
    auto: bool,
    coord_hint: str,
    allowed: list[str] | None = None,
    camera_name: str = "head camera",
    arms: int = 2,
) -> str:
    """System prompt of a fixed_list tracking call: status, subtask_index and the cues of
    the subtask to do now (the elements, as system_prompt)."""
    robot = "a single-arm robot with one gripper" if arms == 1 else "a bimanual (two-arm) robot"
    coords = [e for e in ("box", "contact", "point", "trace") if e in elements]
    fields = [
        '"progress": one sentence on what has been done so far.',
        '"status": status of the current subtask: "in_progress", "done" or "failed" '
        '(use "done" when there is no current subtask yet).',
        '"subtask_index": the number in the plan of the subtask to do now.',
    ]
    rules = dict(ELEMENT_RULES, trace=SINGLE_ARM_TRACE_RULE) if arms == 1 else ELEMENT_RULES
    fields += [rules[e] for e in coords]
    if auto:
        fields.append(
            AUTO_RULE.format(allowed=json.dumps(allowed if allowed is not None else list(elements)))
        )
    fields.append('"task_done": true only if the whole task is visibly complete.')
    parts = [FIXED_TRACK_PROMPT.format(robot=robot)]
    if coords:
        parts.append(
            f"All coordinates refer to the first image (the {camera_name}), in {coord_hint}. "
            "Locate things carefully in that image."
        )
    parts.append("Answer with one JSON object only, with these fields:\n- " + "\n- ".join(fields))
    return "\n\n".join(parts)


def fixed_user_text(
    task: str, step: int, plan: list[dict[str, Any]], index: int | None, current_t: int | None
) -> str:
    """Task, step and the plan with the current subtask marked (index: 0-based, None before
    the first subtask)."""
    lines = [f"Task: {task}", f"Step: {step}", "Plan:"]
    for i, item in enumerate(plan):
        mark = ""
        if index is not None and i < index:
            mark = "  (done)"
        elif i == index:
            since = (
                ""
                if current_t is None
                else f", issued at step {current_t}, {step - current_t} steps ago"
            )
            mark = f"  <- current{since}"
        lines.append(f"{i + 1}. {item['subtask']}{mark}")
    if index is None:
        lines.append("Current subtask: (none yet)")
    return "\n".join(lines)


def parse_plan(reply: dict[str, Any], lowercase: bool = False) -> list[dict[str, Any]]:
    """The subtask list of a plan reply, checked: each item a stage, a sentence, an object
    and a destination (or None)."""
    items = reply.get("subtasks")
    if not isinstance(items, list) or not items:
        raise ValueError("plan reply has no subtasks list")
    plan = []
    for item in items:
        if not isinstance(item, dict) or not str(item.get("subtask") or "").strip():
            raise ValueError(f"plan item without a subtask: {item!r}")
        text = str(item["subtask"]).strip()
        if lowercase:  # single-arm training text has no final period; RoboTwin's keeps it
            text = text.rstrip(".").strip()
        stage = str(item.get("stage") or "other").strip().lower()
        obj = str(item.get("object") or "").strip() or None
        dest = item.get("destination")
        dest = str(dest).strip() or None if dest not in (None, "null") else None
        if lowercase:
            text, obj, dest = text.lower(), obj and obj.lower(), dest and dest.lower()
        arm = str(item.get("arm") or "").strip().lower()
        plan.append(
            {
                "stage": stage if stage in ("pick", "place", "interact") else "other",
                "subtask": text,
                "object": obj,
                "destination": dest,
                "arm": arm if arm in ("left", "right", "both") else None,
            }
        )
    return plan


def parse_json(text: str) -> dict[str, Any]:
    """The JSON object in a model reply (code fences and surrounding prose allowed)."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("no JSON object in reply")
    reply = json.loads(match.group(0))
    if not isinstance(reply, dict):
        raise ValueError("reply JSON is not an object")
    return reply


def encode_jpeg(image: Any, quality: int = 90) -> str:
    """Base64 JPEG for an image_url data URL."""
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(buffer, "JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("ascii")
