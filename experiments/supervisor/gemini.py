"""Gemini Python generation via the local CaP-X OpenRouter proxy."""

import base64
import io
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import requests
from PIL import Image


MODEL = "google/gemini-3.1-pro-preview"
PROXY = "http://127.0.0.1:8110/chat/completions"


def request_body(messages, effort):
    if effort not in ("low", "medium", "high"):
        raise ValueError(f"Unknown Gemini reasoning effort: {effort!r}")
    return {"model": MODEL, "messages": messages, "reasoning_effort": effort,
            "temperature": 1.0, "max_tokens": 20480}


def camera_url(rgb):
    image = io.BytesIO()
    Image.fromarray(rgb).save(image, format="PNG")
    return "data:image/png;base64," + base64.b64encode(image.getvalue()).decode("ascii")


def execution_context(checkpoint, observation):
    return {
        "previous_program": checkpoint.program,
        "cancelled_call": asdict(checkpoint.pending) if checkpoint.pending else None,
        "previous_program_exit": checkpoint.exit_reason,
        "executed_robot_calls": [(asdict(call), outcome) for call, outcome in checkpoint.history],
        "current_gripper_xyz_wxyz_opening": observation["gripper_xyz_wxyz_opening"].tolist(),
    }


def replacement_messages(task_messages, checkpoint, observation):
    """Reconstruct the archived low/high common prompt for historical replays."""
    instruction = (
        "Continue the original stacking task from the current image and gripper state. "
        "The previous program has stopped. Its cancelled call did not execute. "
        "Write a self-contained replacement Python program using the documented tools. "
        "Previously defined Python variables are gone.\n" + json.dumps(execution_context(checkpoint, observation))
    )
    return [*task_messages, {"role": "user", "content": [
        {"type": "text", "text": instruction},
        {"type": "image_url", "image_url": {"url": camera_url(observation["rgb"])}},
    ]}]


@dataclass
class Generation:
    program: str
    response_id: str
    model: str
    finish_reason: str
    seconds: float


def generate(messages, effort="medium", *, raw=False):
    """Generate an initial or replacement program; one request to the proxy."""
    from capx.utils.launch_utils import _extract_code

    body = request_body(messages, effort)
    start = time.monotonic()
    response = requests.post(PROXY, json=body, timeout=(5, 240), allow_redirects=False)
    elapsed = time.monotonic() - start
    response.raise_for_status()
    reply = response.json()
    choice = reply["choices"][0]
    content = choice["message"]["content"]
    program = content if raw else "\n".join(_extract_code(content))
    return Generation(program, reply["id"], reply["model"], choice["finish_reason"], elapsed)


ACTION_EFFORT = {"quick_fix": "low", "replan": "medium"}


def _handoff(checkpoint, view):
    context = execution_context(checkpoint, view)
    context["supervisor_observation"] = view["supervisor_observation"]
    if "block_console" in view:
        context["current_block_console"] = view["block_console"]
    handoff = ("The Python frame has stopped before the cancelled call. That call has not run. "
               "The simulator retains its state. Any new code starts with fresh Python variables. "
               "The current image and supervisor measurements come from the same observation.\n"
               + json.dumps(context))
    return handoff


def quick_fix_messages(env, checkpoint, view):
    instruction = ("Make the smallest local repair to the remaining code that will complete the goal. "
                   "Preserve the previous strategy and valid remaining motions. Adjust only what the "
                   "current observation requires. Return a self-contained executable continuation.\n")
    return [*env._full_prompt, {"role": "user", "content": [
        {"type": "text", "text": instruction + _handoff(checkpoint, view)},
        {"type": "image_url", "image_url": {"url": camera_url(view["rgb"])}}]}]


def archived_action_messages(env, action, checkpoint, view):
    """Reconstruct the original Step 5 action comparison."""
    if action == "quick_fix":
        return quick_fix_messages(env, checkpoint, view)
    if action != "replan":
        raise ValueError(f"No planning request for {action!r}")
    import capx
    import yaml
    from capx.utils.launch_utils import _build_multi_turn_decision_prompt_legacy
    template = getattr(env.cfg, "multi_turn_prompt", None)
    if not template:
        # The lightweight fixtures construct CodeExecEnvConfig directly. Both
        # stacking tasks use the same upstream visual-feedback template.
        config = (Path(capx.__file__).resolve().parents[1] / "env_configs/cube_stack"
                  / "franka_robosuite_cube_stack_multiturn_vf.yaml")
        template = yaml.safe_load(config.read_text())["env"]["cfg"]["multi_turn_prompt"]
    executed = "\n".join(f"{call.name}(**{call.arguments!r})  # {result}"
                         for call, result in checkpoint.history)
    error = checkpoint.exit_reason if checkpoint.exit_reason not in (None, "program ended") else ""
    prompt = template.format(executed_code=executed, console_stdout="", console_stderr=error)
    return _build_multi_turn_decision_prompt_legacy({"full_prompt": env._full_prompt},
                                                    _handoff(checkpoint, view) + "\n" + prompt,
                                                    camera_url(view["rgb"]))


def action_program(action, raw_reply):
    from capx.utils.launch_utils import _extract_code, _parse_multi_turn_decision
    if action == "replan":
        decision, raw_reply = _parse_multi_turn_decision(raw_reply)
        if decision == "finish":
            return None
    elif action != "quick_fix":
        raise ValueError(f"No planning response for {action!r}")
    return "\n".join(_extract_code(raw_reply))


SUPERVISOR_REASSESSMENT = (
    "A supervisor paused the program before the action identified in the console because the "
    "remaining plan may fail. That action has not executed. Reassess the current image, the "
    "completed actions, and the task goal. If further action is needed, regenerate Python for "
    "the next steps using the current scene. Choose FINISH only if the physical goal is already met."
)


TARGET_RECHECK = (
    "The supervisor estimates that the pending move aims at an earlier cube position. "
    "In the replacement program, call get_object_pose for the target cube before computing "
    "the move. If the view is occluded, obtain a clear view and measure again."
)


GRASP_RECHECK = (
    "The close command returned, but the supervisor could not confirm that red is in the gripper. "
    "Before carrying, use a short vertical lift and a fresh observation of red to check whether "
    "it rose with the gripper. If red is still on the table, open, reacquire red at its current "
    "pose, and verify the lift. Keep a confirmed grasp and use the fresh green pose for placement. "
    "After opening the gripper, you may end the block for visual feedback with the gripper open. "
    "If withdrawing, first lift straight up above the release point before any lateral or home motion."
)


REACQUIRE_BRANCH = (
    "Implement that decision in the generated Python as an explicit if/else. Compare red's "
    "fresh post-lift height with its measured pre-lift height. If it stayed near the table, "
    "open the gripper, remeasure red, sample a fresh grasp, grasp it and lift again. "
    "Verify the second lift before computing the placement offset; if possession remains "
    "uncertain, end the block for feedback."
)


def carry_recovery_notice(view):
    """Describe a stale carry using only the program's public readings and the monitor."""
    z = view.get("supervisor_observation", {})
    fields = z.get("four_fields", {})
    if fields.get("next_action") != "move" or fields.get("target_agreement") != "aims_at_old":
        return ""
    def xyz(value):
        return [round(float(x), 4) for x in value] if value is not None else None

    grip = z["gripper"]
    context = {
        "cancelled_move_xyz": xyz(z["pending"]["xyz"]),
        "current_gripper_xyz": xyz(grip["xyz"]) if grip["valid"] else None,
        "previous_action": fields["previous_action"],
        "red_possession_estimate": fields["red_state"],
        "last_program_pose_xyz": {color: xyz(view.get("last_program_pose", {}).get(color))
                                  for color in ("red", "green")},
    }
    if "live_program_bindings" in view:
        context["live_python_names"] = view["live_program_bindings"]
        instructions = (
            "The original Python module is still live. Reuse its listed names, grasp orientation, "
            "cube extents and grasp-to-red offset directly. Output concise executable repair code "
            "without comments or copied numeric arrays. The cancelled carry uses an old green pose."
        )
        if fields["previous_action"] == "close_ok" and fields["red_state"] == "unknown":
            instructions += (
                " While closed, lift clear and measure red. If its z did not rise above its pre-grasp height, "
                "open, measure red, sample a new grasp, close, lift and verify again. Update the offset "
                "using the new grasp and its pre-grasp red pose. After either verified grasp, execute "
                "the same placement path in this block."
            )
        return instructions + (
            " Green is the support cube on the tabletop. Measure it with get_object_pose after moving "
            "to a clear view. Check its z against its earlier tabletop reading. If it differs by more "
            "than half a cube height, treat the reading as occluded: keeping red held, move home "
            "before placement and read green again. Place using the fresh green pose, both cube heights "
            "and the verified grasp offset. End immediately after open_gripper()."
            "\nObserved at interruption: "
        ) + json.dumps(context, separators=(",", ":"), allow_nan=False)
    instructions = (
        "The cancelled carry aims at an earlier cube position. Coordinates below are in metres "
        "in the robot base frame. Last program readings are historical. Reuse the program's "
        "grasp orientation and tools. Generate concise executable Python for one recovery block."
    )
    if fields["previous_action"] == "close_ok" and fields["red_state"] == "unknown":
        instructions += (
            " Check possession with a vertical lift and get_object_pose('red cube'). Compare its z "
            "with the pre-lift red reading. Write an actual conditional: if red stayed on the table, "
            "open, remeasure red, sample a fresh grasp, grasp, lift and measure red again. "
            "Use the successful grasp's offset. Both successful paths must join the SAME placement "
            "code below, including after a successful retry. If the retry also misses, leave the "
            "block for native feedback."
        )
    return instructions + (
        " For placement, obtain a clear view while holding red, call get_object_pose('green cube', "
        "return_bbox_extent=True), compute placement from the fresh pose and current grasp, then "
        "place and open the gripper. End the block immediately after release; the goal is the "
        "released stack and native feedback will check it. Omit the home motion."
        "\nObserved at interruption: "
    ) + json.dumps(context, separators=(",", ":"), allow_nan=False)


def replacement_planner(env, *, archived_quick_fix=False, explain_interruption=False,
                        include_target_evidence=False, grasp_check=None, carry_handoff=False):
    """Quick Fix or the pinned CaP-X runner's actual feedback turn."""
    from capx.envs.launch import LaunchArgs
    from capx.envs.trial import _handle_multi_turn_step
    from capx.utils.launch_utils import _extract_code, _load_config
    from .trajectory import Plan

    if grasp_check not in (None, "verify", "branch"):
        raise ValueError(f"Unknown grasp check: {grasp_check}")
    images, base64_history, errors = [], [], []

    def plan(action, checkpoint, view):
        if action == "replan":
            path = getattr(env, "supervisor_task_config", None)
            if path is None:
                from .pilot import task_config_path
                case = {"DisturbedCubeStack": "stale", "FrankaRobosuiteCubesLowLevel": "ordinary",
                        "FrankaRobosuiteCubesRestackLowLevel": "missed"}[type(env.low_level_env).__name__]
                path = task_config_path(case)
            args = LaunchArgs(config_path=str(path))
            factory, config, _ = _load_config(args)
            block = view["native_block"]
            prompt = factory["cfg"]["multi_turn_prompt"]
            if checkpoint.pending is not None and (explain_interruption or include_target_evidence or grasp_check or carry_handoff):
                notice = SUPERVISOR_REASSESSMENT
                fields = view.get("supervisor_observation", {}).get("four_fields", {})
                if include_target_evidence and fields.get("target_agreement") == "aims_at_old":
                    notice += " " + TARGET_RECHECK
                if (grasp_check and fields.get("previous_action") == "close_ok"
                        and fields.get("next_action") == "move" and fields.get("red_state") == "unknown"):
                    notice += " " + GRASP_RECHECK
                    if grasp_check == "branch":
                        notice += " " + REACQUIRE_BRANCH
                if carry_handoff:
                    detail = carry_recovery_notice(view)
                    if detail:
                        # Native CaP-X formats its feedback template after this insertion.
                        notice += "\n" + detail.replace("{", "{{").replace("}", "}}")
                prompt = notice + "\n\n" + prompt
            decision, code, _, _, _ = _handle_multi_turn_step(
                env=env, obs=env._get_observation(), args=args, config=config,
                visual_differencing_args=args, multi_turn_prompt=prompt,
                code_blocks=block["blocks"], code_block_idx=len(block["blocks"]),
                info_step=block, task_description=env._task_prompt,
                visual_feedback_imgs=images, visual_feedback_base64_history=base64_history,
                stderr_history=errors)
            if decision == "finish":
                return Plan(None, "capx:finish")
            if decision != "regenerate":
                raise ValueError(f"Unexpected CaP-X decision {decision!r}")
            return Plan("\n".join(_extract_code(code)), "capx:regenerate")
        # Use the same current RGB render path as native visual feedback.
        # The supervisor estimates also use depth, which has a separate render path.
        if action != "quick_fix":
            raise ValueError(f"No planner for {action!r}")
        view = dict(view, rgb=env.render())
        if archived_quick_fix:
            view.pop("block_console", None)
        response = generate(quick_fix_messages(env, checkpoint, view), "low", raw=True)
        return Plan(action_program(action, response.program), response.response_id)
    return plan
