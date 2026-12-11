"""Subprocess environment workers for the continuous PPO trainers.

Policy inference, PPO updates, evaluation, and curriculum decisions stay in the
parent process. Each worker owns one environment and receives the current reset
settings with every reset. All workers receive their actions before results are
collected, so physics steps can run concurrently.
"""

from __future__ import annotations

import multiprocessing as mp
import traceback
from types import SimpleNamespace


def _worker(connection, env_config, seed):
    env = None
    try:
        # Import inside the worker so this module remains safe under Windows spawn.
        from sac.train_sac import make_sac_env

        env = make_sac_env(env_config, seed)
        connection.send((True, (env.observation_space.shape, env.action_space.shape)))
        while True:
            command, payload = connection.recv()
            if command == "step":
                result = env.step(payload)
            elif command == "reset":
                seed, settings = payload
                wrapper = env._reset_curriculum_wrapper
                wrapper.max_distance = settings["max_distance"]
                wrapper.max_angle = settings["max_angle"]
                wrapper.agent_start_clearance = settings["agent_start_clearance"]
                wrapper.set_natural_start_probability(settings["probability"])
                result = env.reset(seed=seed)
            elif command == "close":
                break
            else:
                raise ValueError(f"Unknown environment worker command: {command}")
            connection.send((True, result))
    except EOFError:
        pass
    except BaseException:
        try:
            connection.send((False, traceback.format_exc()))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        if env is not None:
            env.close()
        connection.close()


class _ResetSettings:
    """Parent-side copy of the settings applied at the next worker reset."""

    def __init__(self, agent_start_clearance):
        self.max_distance = None
        self.max_angle = None
        self.agent_start_clearance = agent_start_clearance
        self.probability = None

    def set_natural_start_probability(self, probability):
        self.probability = probability

    def payload(self):
        return vars(self).copy()


class ParallelEnv:
    def __init__(self, context, env_config, seed):
        self.connection, worker_connection = context.Pipe()
        self.process = context.Process(
            target=_worker, args=(worker_connection, env_config, seed), daemon=True
        )
        self._reset_curriculum_wrapper = _ResetSettings(
            getattr(env_config, "agent_start_clearance", 5.0)
        )
        self._pending_step = False
        try:
            self.process.start()
        except BaseException:
            self.connection.close()
            worker_connection.close()
            raise
        worker_connection.close()

    def _receive(self):
        try:
            ok, result = self.connection.recv()
        except (EOFError, OSError) as exc:
            raise RuntimeError("PPO environment worker exited unexpectedly") from exc
        if not ok:
            raise RuntimeError(f"PPO environment worker failed:\n{result}")
        return result

    def finish_startup(self):
        observation_shape, action_shape = self._receive()
        self.observation_space = SimpleNamespace(shape=observation_shape)
        self.action_space = SimpleNamespace(shape=action_shape)

    def reset(self, *, seed):
        if self._pending_step:
            raise RuntimeError("Cannot reset an environment with a pending step")
        self.connection.send(("reset", (seed, self._reset_curriculum_wrapper.payload())))
        return self._receive()

    def step_async(self, action):
        if self._pending_step:
            raise RuntimeError("Environment already has a pending step")
        self.connection.send(("step", action))
        self._pending_step = True

    def step_wait(self):
        if not self._pending_step:
            raise RuntimeError("No environment step is pending")
        try:
            return self._receive()
        finally:
            self._pending_step = False

    def close(self):
        try:
            if self.process.is_alive():
                self.connection.send(("close", None))
        except (BrokenPipeError, EOFError, OSError):
            pass
        finally:
            self.connection.close()
            self.process.join(timeout=5)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join()


def make_parallel_envs(env_config, seed, num_envs):
    """Start all workers concurrently; clean up all of them if startup fails."""
    context = mp.get_context("spawn")
    envs = []
    try:
        for index in range(num_envs):
            envs.append(ParallelEnv(context, env_config, seed + index))
        for env in envs:
            env.finish_startup()
        return envs
    except BaseException:
        for env in envs:
            env.close()
        raise
