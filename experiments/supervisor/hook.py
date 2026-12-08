"""Run CaP-X Python against a persistent simulator, deciding before public motions."""

import inspect
import io
import multiprocessing
import sys
import time
import traceback
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from copy import deepcopy
from dataclasses import dataclass
from functools import partial


MOTIONS = {"goto_pose", "home_pose", "open_gripper", "close_gripper"}
EFFORT = {"fast": "low", "deep": "high"}


@dataclass(frozen=True)
class Call:
    name: str
    arguments: dict


@dataclass(frozen=True)
class Checkpoint:
    pending: Call | None
    history: tuple[tuple[Call, str], ...]
    program: str
    exit_reason: str | None = None

    @property
    def choices(self):
        return ("continue", "quick_fix", "replan") if self.pending else ()


class LegacyCheckpoint(Checkpoint):
    @property
    def choices(self):
        return ("continue", "fast", "deep") if self.pending else ("fast", "deep")


def _call_tool(pipe, name, *args, **kwargs):
    pipe.send(("call", (name, args, kwargs)))
    ok, result = pipe.recv()
    if not ok:
        raise result
    return result


def _execute(pipe, program, names):
    namespace = {name: partial(_call_tool, pipe, name) for name in names}
    namespace["__name__"] = "__main__"
    try:
        exec(program, namespace)
    except BaseException as exc:
        pipe.send(("exit", f"{type(exc).__name__}: {exc}"))
    else:
        pipe.send(("exit", "program ended"))
    finally:
        pipe.close()


def _execute_native_blocks(pipe, program, names):
    """Keep live module variables when CaP-X regenerates at an interrupted call."""
    out, err = io.StringIO(), io.StringIO()

    def report(event, data, line=None):
        pipe.send((event, data, line, out.getvalue(), err.getvalue()))
        for stream in (out, err):
            stream.seek(0)
            stream.truncate()

    def tool(name, *args, **kwargs):
        report("call", (name, args, kwargs), sys._getframe(1).f_lineno)
        command, value = pipe.recv()
        if command == "list_bindings":
            # Share names only; arrays and other program values stay inside this worker.
            public_names = sorted(
                key for key in namespace
                if isinstance(key, str) and key.isidentifier() and not key.startswith("_") and key not in names
            )
            pipe.send(public_names)
            command, value = pipe.recv()
        if command == "regenerate":
            # This call stays parked. The parent terminates the worker at the
            # end, so no finally/except in the abandoned frame can move the arm.
            run_blocks(value)
        if not command:
            raise value
        return value

    namespace = {name: partial(tool, name) for name in names}
    namespace["__name__"] = "__main__"

    def run_blocks(code):
        while True:
            reason = "program ended"
            try:
                exec(code, namespace)
            except BaseException as exc:
                reason = f"{type(exc).__name__}: {exc}"
                traceback.print_exc(file=err)
            report("exit", reason)
            command, code = pipe.recv()
            if command != "regenerate":
                raise RuntimeError("Expected a new native block")

    with redirect_stdout(out), redirect_stderr(err):
        run_blocks(program)


@contextmanager
def _program_process(program, names, native_feedback):
    # Only the Python frame lives in this child. The simulator, APIs and
    # controllers stay in the parent, including during replacement planning.
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=_execute_native_blocks if native_feedback else _execute,
                         args=(child, program, tuple(names)))
    worker.start()
    child.close()
    try:
        yield parent
    finally:
        # A cancelled call is still waiting for its reply. Discard its entire
        # frame, including any except/finally blocks that could issue motions.
        if worker.is_alive():
            worker.kill()
        worker.join()
        worker.close()
        parent.close()


def resolved_call(name, function, args, kwargs):
    bound = inspect.signature(function).bind(*args, **kwargs)
    bound.apply_defaults()
    arguments = {
        key: value.tolist() if hasattr(value, "tolist") else deepcopy(value)
        for key, value in bound.arguments.items()
    }
    return Call(name, arguments)


def planner_observation(env):
    """Capture only the current camera view and measured gripper pose/opening."""
    return {
        "rgb": env.render(),
        "gripper_xyz_wxyz_opening": env.low_level_env.get_observation()["robot_cartesian_pos"].copy(),
    }


def run_supervised(env, program, decide, replan, *, observe=planner_observation, timeout_s=1000,
                   dispatch=None, clock=time.monotonic, on_terminal=None, legacy_actions=False,
                   native_feedback=None, stop_at_program_exit=False, finish_on_stack=True,
                   max_blocks=None, include_live_bindings=False):
    """Run on an already-reset CaP-X Franka env until success, timeout or planner FINISH.

    With current actions, only a pending motion is a decision. An unfinished
    block returns to native feedback automatically. Single-intervention
    benchmarks can stop at that boundary with stop_at_program_exit.
    decide(checkpoint) returns a valid choice. replan(action, checkpoint,
    observation) returns fresh Python or None for a native FINISH decision.
    Generated code uses the documented CaP-X tool functions and Python imports.
    Pass timeout_s=None to keep only the simulator step limit.
    Set finish_on_stack=False for native-style evaluation through block-end
    feedback, including the planner's final confirmation of a successful stack.
    """
    functions = env._apis["FrankaControlApi"].functions()
    if native_feedback is None:
        native_feedback = not legacy_actions
    robot = env.low_level_env
    history = []
    checkpoint_type = LegacyCheckpoint if legacy_actions else Checkpoint
    first_replacement_motion = False
    deadline = float("inf") if timeout_s is None else clock() + timeout_s
    blocks = []

    def finish(status):
        if on_terminal is not None:
            on_terminal(status)
        return status

    while True:
        if clock() >= deadline:
            return finish("timeout")
        if max_blocks is not None and len(blocks) >= max_blocks:
            return finish("native_block_limit")
        blocks.append(program)
        stdout, stderr = io.StringIO(), io.StringIO()
        with _program_process(program, functions, native_feedback) as pipe:
            worker_lost = False
            while True:
                if finish_on_stack and robot.task_completed():
                    return finish("success")
                remaining = deadline - clock()
                if (remaining <= 0 or robot._sim_step_count >= robot.max_steps
                        or not pipe.poll(None if timeout_s is None else remaining)):
                    return finish("timeout")
                try:
                    packet = pipe.recv()
                    event, data = packet[:2]
                    if native_feedback:
                        line, child_out, child_err = packet[2:]
                        stdout.write(child_out)
                        stderr.write(child_err)
                except (EOFError, ConnectionResetError):
                    event, data = "exit", "program process exited unexpectedly"
                    worker_lost = True
                    stderr.write(data + "; Python variables from this worker were lost.\n")
                if event == "exit" and stop_at_program_exit:
                    return finish(data)
                if event == "exit" and native_feedback and "terminated episode" in stderr.getvalue():
                    return finish("timeout")
                pending = None
                if event == "call":
                    name, args, kwargs = data
                    function = functions[name]
                    if name in MOTIONS:
                        try:
                            pending = resolved_call(name, function, args, kwargs)
                        except TypeError as exc:
                            pipe.send((False, exc))
                            continue

                if event == "exit" or (pending and not first_replacement_motion):
                    checkpoint = checkpoint_type(pending, tuple(history), program,
                                            data if event == "exit" else None)
                    if pending is None and not legacy_actions:
                        choice = "replan"
                    else:
                        choice = decide(checkpoint)
                        if choice not in checkpoint.choices:
                            raise ValueError(f"{choice!r} invalid; choose from {checkpoint.choices}")
                    if choice != "continue":
                        if choice == "replan" and native_feedback:
                            if clock() >= deadline:
                                return finish("timeout")
                            if pending:
                                stderr.write(f"Supervisor interrupted line {line} before {name} executed.\n")
                            feedback = dict(blocks=blocks.copy(), stdout=stdout.getvalue(),
                                            stderr=stderr.getvalue())
                            view = dict(observe(env), native_block=feedback) if pending else {"native_block": feedback}
                            if pending and include_live_bindings:
                                pipe.send(("list_bindings", None))
                                view["live_program_bindings"] = pipe.recv()
                            if clock() >= deadline:
                                return finish("timeout")
                            program = replan(choice, checkpoint, view)
                            if clock() >= deadline:
                                return finish("timeout")
                            if program is None:
                                return finish("planner_finished")
                            first_replacement_motion = pending is not None
                            if worker_lost:
                                break  # Start the regenerated block in a fresh worker.
                            if max_blocks is not None and len(blocks) >= max_blocks:
                                return finish("native_block_limit")
                            blocks.append(program)
                            stdout, stderr = io.StringIO(), io.StringIO()
                            pipe.send(("regenerate", program))
                            continue
                        break

                if clock() >= deadline:
                    return finish("timeout")
                if pending:
                    first_replacement_motion = False
                try:
                    with redirect_stdout(stdout if native_feedback else sys.stdout), redirect_stderr(
                            stderr if native_feedback else sys.stderr):
                        if dispatch is None:
                            result = function(*args, **kwargs)
                        else:
                            result = dispatch(name, function, args, kwargs)
                except Exception as exc:
                    if pending:
                        history.append((pending, f"{type(exc).__name__}: {exc}"))
                    pipe.send((False, exc))
                else:
                    if pending:
                        history.append((pending, "returned"))
                    pipe.send((True, result))

        if worker_lost and native_feedback and not legacy_actions:
            continue
        if clock() >= deadline:
            return finish("timeout")
        observation = observe(env)
        if choice == "quick_fix" and native_feedback:
            observation = dict(observation, block_console={
                "interrupted_line": line, "stdout": stdout.getvalue(), "stderr": stderr.getvalue(),
            })
        if clock() >= deadline:
            return finish("timeout")
        program = replan(EFFORT[choice] if legacy_actions else choice, checkpoint, observation)
        if clock() >= deadline:
            return finish("timeout")
        if program is None:
            return finish("planner_finished")
        first_replacement_motion = True
