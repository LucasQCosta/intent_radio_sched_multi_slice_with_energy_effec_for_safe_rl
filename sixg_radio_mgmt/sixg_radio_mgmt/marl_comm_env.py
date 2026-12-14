from typing import Callable, Optional, Tuple, Type, TypeVar, Union

import numpy as np
from gymnasium import spaces
from pettingzoo import AECEnv
from pettingzoo.utils import agent_selector, wrappers
from ray.rllib.env.multi_agent_env import MultiAgentEnv

from .comm_env import CommunicationEnv


class MARLCommEnv(MultiAgentEnv):
    def __init__(
        self,
        *args,
        **kwargs,
    ):
        self.comm_env = CommunicationEnv(*args, **kwargs)
        self.agents = {
            "player_" + str(r)
            for r in range(self.comm_env.max_number_slices + 1)
        }
        self._agent_ids = set(self.agents)
        self._obs_space_in_preferred_format = True
        self.observation_space = self.comm_env.observation_space
        self._action_space_in_preferred_format = True
        self.action_space = self.comm_env.action_space

        super().__init__()

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ):
        """Reset the wrapped multi-agent environment."""

        if options is None:
            options = {
                "initial_episode": -1,
            }
        else:
            options = dict(options)
            options.setdefault(
                "initial_episode",
                -1,
            )

        reset_result = self.comm_env.reset(
            seed=seed,
            options=options,
        )

        # Evita que um erro no ambiente interno seja propagado como
        # "cannot unpack non-iterable NoneType object".
        if reset_result is None:
            raise RuntimeError(
                "CommunicationEnv.reset() returned None. "
                "It must return a tuple: (observations, infos)."
            )

        if (
            not isinstance(reset_result, tuple)
            or len(reset_result) != 2
        ):
            raise TypeError(
                "CommunicationEnv.reset() must return exactly "
                "(observations, infos), but received "
                f"{type(reset_result).__name__}: {reset_result!r}"
            )

        obs, infos = reset_result

        # MARLCommEnv sempre deve produzir observações por agente.
        if not isinstance(obs, dict):
            raise TypeError(
                "MARLCommEnv.reset() expected a dictionary of "
                "multi-agent observations, but received "
                f"{type(obs).__name__}."
            )

        if infos is None:
            infos = {}

        if not isinstance(infos, dict):
            raise TypeError(
                "CommunicationEnv.reset() infos must be a "
                f"dictionary, received {type(infos).__name__}."
            )

        normalized_infos = {}

        for agent_id in obs.keys():
            agent_info = infos.get(
                agent_id,
                {},
            )

            if agent_info is None:
                agent_info = {}

            if not isinstance(agent_info, dict):
                raise TypeError(
                    f"infos['{agent_id}'] must be a dictionary, "
                    f"received {type(agent_info).__name__}."
                )

            agent_info = dict(agent_info)

            # Nenhuma ação foi realizada no reset.
            agent_info.setdefault(
                "cost",
                0.0,
            )

            normalized_infos[agent_id] = agent_info

        # Este return deve estar no nível do método, não dentro do for
        # nem dentro de algum bloco if.
        return obs, normalized_infos

    def step(self, action_dict):
        (
            obs,
            rewards,
            termination,
            truncation,
            infos,
        ) = self.comm_env.step(action_dict)

        if isinstance(action_dict, dict):
            terminated = {
                agent_id: bool(termination)
                for agent_id in self.agents
            }

            truncated = {
                agent_id: bool(truncation)
                for agent_id in self.agents
            }

            terminated["__all__"] = bool(
                termination
            )

            truncated["__all__"] = bool(
                truncation
            )

        else:
            terminated = bool(termination)
            truncated = bool(truncation)

        if isinstance(obs, dict):
            if not isinstance(infos, dict):
                raise TypeError(
                    "CommunicationEnv.step() must return "
                    "a per-agent info dictionary, received "
                    f"{type(infos).__name__}."
                )

            for agent_id in obs:
                if agent_id not in infos:
                    raise KeyError(
                        f"Missing infos['{agent_id}'] "
                        "in CommunicationEnv.step()."
                    )

                if not isinstance(
                    infos[agent_id],
                    dict,
                ):
                    raise TypeError(
                        f"infos['{agent_id}'] must be a dictionary, "
                        f"received "
                        f"{type(infos[agent_id]).__name__}."
                    )

                if "cost" not in infos[agent_id]:
                    raise KeyError(
                        f"Missing infos['{agent_id}']['cost'] "
                        "in CommunicationEnv.step()."
                    )

                cost = float(
                    infos[agent_id]["cost"]
                )

                if not np.isfinite(cost):
                    raise ValueError(
                        f"Non-finite cost for agent "
                        f"'{agent_id}': {cost}."
                    )

        return (
            obs,
            rewards,
            terminated,
            truncated,
            infos,
        )

    def set_agent_functions(
        self,
        obs_space_format: Optional[
            Callable[[dict], Union[np.ndarray, dict]]
        ] = None,
        action_format: Optional[
            Callable[[Union[np.ndarray, dict]], np.ndarray]
        ] = None,
        calculate_reward: Optional[
            Callable[[dict], Union[float, dict]]
        ] = None,
        calculate_cost: Optional[
            Callable[[dict, Optional[Union[np.ndarray, dict]]], float,]
                                 ] = None,
        obs_space: spaces.Space = spaces.Space(),
        action_space: spaces.Space = spaces.Space(),
    ):
        self.observation_space = obs_space
        self.action_space = action_space
        self.comm_env.set_agent_functions(
            obs_space_format,
            action_format,
            calculate_reward,
            calculate_cost,
            obs_space,
            action_space,
        )
