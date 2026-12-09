from os import getcwd
from pathlib import Path

import numpy as np
import ray
from tqdm import tqdm

from agents.ib_sched import IBSched
from agents.mapf import MAPF
from agents.marr import MARR
from agents.ray_agent import RayAgent
from agents.ray_agent_ppo_lag import RayAgentPPOLag
from agents.sb3_sched import IBSchedSB3
from agents.sched_colran import SchedColORAN
from agents.sched_twc import SchedTWC
from associations.mult_slice import MultSliceAssociation
from associations.mult_slice_seq import MultSliceAssociationSeq
from channels.mimic_quadriga import MimicQuadriga
from channels.quadriga import QuadrigaChannel
from channels.quadriga_seq import QuadrigaChannelSeq
from mobilities.simple import SimpleMobility
from sixg_radio_mgmt import MARLCommEnv
from traffics.mult_slice import MultSliceTraffic
from agents.energ_effic_ib_sched import energy_efficiency_IBSched
from agents.energ_effic_ib_sched_ppo_lag import (
    energy_efficiency_IBSchedPPOLag,
)

import os
DEBUG_RLLIB_LOCAL = os.environ.get("RLLIB_DEBUG_LOCAL") == "1"

scenarios = {
    # "hyperparam_opt_mult_slice": MultSliceAssociation,
    "mult_slice_seq": MultSliceAssociationSeq,
    # "mult_slice": MultSliceAssociation,
    # "mult_slice_overfit": MultSliceAssociation,
    # "finetune_mult_slice_seq": MultSliceAssociationSeq,
}

agents = {
    "ener_effic_ib_sched_ppo_lag_rewarde_cost_qos_lambda_zero": {
        "class": energy_efficiency_IBSchedPPOLag,
        "rl": True,
        "train": False,
        "test": True,
        "restore": False,
        "load_method": "best",
        
        "enable_masks": False,
        "debug_mode": False,
        "stochastic_policy": False,
        "param_config_mode": "default",
        "ray": True,
        "ray_algo": "ppo_lag",
        "shared_policies": False,

        # PPO-Lag
        "cost_limit": 1.0,
        "lambda_lr": 0.01,
        "use_cost_threshold": True,
        "cost_gamma": 0.99,
        "cost_lambda": 0.95,
        "cost_vf_loss_coeff": 1.0,
        "normalize_lagrangian_advantage": True,
        "require_cost_in_info": True,
        "require_cost_critic": True,
    }
}

# Reward= [-2,1]
# Cost = - Reward + 1 = (0,3) 
env_config_scenarios = {
    "mult_slice_seq": {
        "seed": 10,
        "seed_test": 15,
        "channel_class": QuadrigaChannelSeq,
        "traffic_class": MultSliceTraffic,
        "mobility_class": SimpleMobility,
        "root_path": str(Path(__file__).resolve().parent),
        "training_epochs": 20,
        "enable_evaluation": True,
        "initial_training_episode": 20,
        "max_training_episodes": 80,
        "initial_testing_episode": 0,
        "test_episodes": 20,
        "episode_evaluation_freq": 10,
        "number_evaluation_episodes": 20,
        "checkpoint_episode_freq": 10,
        "eval_initial_env_episode": 80,
        "save_hist": False,
        "enable_random_episodes": True,
        "generator_mode": False,
        "number_rollout_workers": 10,
        "agents": [
            "ener_effic_ib_sched_ppo_lag_rewarde_cost_qos_lambda_zero",
        ],
        "number_scenarios": 10,
        # Remova esta chave para executar todos: 0, 1, ..., number_scenarios - 1.
        #"scenario_ids": [2],
        "scenarios_skip_episodes": 100,
    }
}

def env_creator(env_config, only_env=True):
    initial_episode_number = env_config.get(
        "initial_episode_number", env_config["initial_training_episode"]
    )
    max_episode_number = env_config.get(
        "max_episode_number", env_config["max_training_episodes"]
    )
    marl_comm_env = MARLCommEnv(
        env_config["channel_class"],
        env_config["traffic_class"],
        env_config["mobility_class"],
        env_config["association_class"],
        "mult_slice",
        env_config["agent"],
        env_config["seed"],
        root_path=env_config["root_path"],
        initial_episode_number=initial_episode_number,
        simu_name=env_config["scenario"],
        save_hist=env_config["save_hist"],
        max_episode_number=max_episode_number,
        enable_random_episodes=env_config["enable_random_episodes"],
        generator_mode=env_config.get("generator_mode", False),
    )
    eval_env = MARLCommEnv(
        env_config["channel_class"],
        env_config["traffic_class"],
        env_config["mobility_class"],
        env_config["association_class"],
        "mult_slice",
        env_config["agent"],
        env_config["seed"],
        root_path=env_config["root_path"],
        initial_episode_number=env_config["eval_initial_env_episode"],
        simu_name=env_config["scenario"],
        save_hist=env_config["save_hist"],
        max_episode_number=env_config["eval_initial_env_episode"]
        + env_config["number_evaluation_episodes"],
        enable_random_episodes=False,
        generator_mode=env_config.get("generator_mode", False),
    )
    if env_config["rl"]:
        agent = env_config["agent_class"](
            env=marl_comm_env,
            max_number_ues=marl_comm_env.comm_env.max_number_ues,
            max_number_slices=marl_comm_env.comm_env.max_number_slices,
            max_number_basestations=marl_comm_env.comm_env.max_number_basestations,
            num_available_rbs=marl_comm_env.comm_env.num_available_rbs,
            eval_env=eval_env if env_config["enable_evaluation"] else None,
            agent_name=env_config["agent"],
            seed=env_config["seed"],
            episode_evaluation_freq=env_config["episode_evaluation_freq"],
            number_evaluation_episodes=env_config[
                "number_evaluation_episodes"
            ],
            checkpoint_episode_freq=env_config["checkpoint_episode_freq"],
            eval_initial_env_episode=env_config["eval_initial_env_episode"],
        )
    else:
        agent = env_config["agent_class"](
            marl_comm_env,
            marl_comm_env.comm_env.max_number_ues,
            marl_comm_env.comm_env.max_number_slices,
            marl_comm_env.comm_env.max_number_basestations,
            marl_comm_env.comm_env.num_available_rbs,
            seed=env_config["seed"],
        )
    marl_comm_env.set_agent_functions(
        agent.obs_space_format,
        agent.action_format,
        agent.calculate_reward,
        getattr(agent, "calculate_cost", None),
        agent.get_obs_space(),
        agent.get_action_space(),
    )
    eval_env.set_agent_functions(
        agent.obs_space_format,
        agent.action_format,
        agent.calculate_reward,
        getattr(agent, "calculate_cost", None),
        agent.get_obs_space(),
        agent.get_action_space(),
    )
    agent.init_agent()

    if only_env:
        return marl_comm_env
    else:
        return marl_comm_env, agent


for scenario in scenarios.keys():
    for agent_name in env_config_scenarios[scenario]["agents"]:
        env_config = env_config_scenarios[scenario].copy()
        env_config["scenario"] = scenario
        env_config["agent_class"] = agents[agent_name]["class"]
        env_config["association_class"] = scenarios[scenario]
        env_config["rl"] = agents[agent_name]["rl"]
        if "cost_limit" in agents[agent_name]:
            env_config["cost_limit"] = agents[agent_name]["cost_limit"]
        if "lambda_lr" in agents[agent_name]:
            env_config["lambda_lr"] = agents[agent_name]["lambda_lr"]
        if "use_cost_threshold" in agents[agent_name]:
            env_config["use_cost_threshold"] = agents[agent_name]["use_cost_threshold"]
        enable_finetune = agents[agent_name].get("enable_finetune", False)
        
        # --------------------------------------------------
        # Modo debug para RLlib/Ray
        # --------------------------------------------------
        if DEBUG_RLLIB_LOCAL:
            print("[DEBUG_RLLIB_LOCAL] Rodando RLlib com configuração reduzida.")

            # O mais importante: evita rollout workers remotos.
            env_config["number_rollout_workers"] = 0

            # Facilita debug evitando avaliação remota/extra.
            env_config["enable_evaluation"] = False

            # Reduz o tempo de execução durante debug.
            env_config["scenario_ids"] = env_config.get("scenario_ids", [0])[:1]
            env_config["training_epochs"] = 1
            env_config["max_training_episodes"] = env_config["initial_training_episode"] + 1
        
        env_config["enable_finetune"] = enable_finetune
        if enable_finetune:
            env_config["base_agent"] = agents[agent_name]["base_agent"]
            env_config["base_scenario"] = agents[agent_name]["base_scenario"]
            env_config["load_method"] = agents[agent_name]["load_method"]

        number_scenarios = env_config.get("number_scenarios", 1)
        scenario_ids = env_config.get(
            "scenario_ids",
            list(range(number_scenarios)),
        )

        # Valores-base do cenário 0. Para acessar qualquer cenário diretamente,
        # o intervalo correspondente é obtido pelo seu ID.
        base_initial_training_episode = env_config["initial_training_episode"]
        base_max_training_episodes = env_config["max_training_episodes"]
        base_initial_testing_episode = env_config["initial_testing_episode"]
        base_eval_initial_env_episode = env_config["eval_initial_env_episode"]
        scenarios_skip_episodes = env_config.get("scenarios_skip_episodes", 0)

        for scenario_number in scenario_ids:
            print(f"\n{'=' * 60}")
            print(f"Executando cenário número: {scenario_number}")
            print(f"{'=' * 60}\n")
            scenario_offset = scenario_number * scenarios_skip_episodes

            env_config["initial_training_episode"] = (
                base_initial_training_episode + scenario_offset
            )
            env_config["max_training_episodes"] = (
                base_max_training_episodes + scenario_offset
            )
            env_config["initial_testing_episode"] = (
                base_initial_testing_episode + scenario_offset
            )
            env_config["eval_initial_env_episode"] = (
                base_eval_initial_env_episode + scenario_offset
            )

            env_config["agent"] = agent_name + f"_{str(scenario_number)}"
            marl_comm_env, agent = env_creator(env_config, False)  # type: ignore
            enable_ray = agents[agent_name].get("ray", False)
            if enable_ray:
                param_config_mode = agents[agent_name].get(
                    "param_config_mode", "default"
                )
                param_config_scenario = agents[agent_name].get(
                    "param_config_scenario", None
                )
                param_config_agent = agents[agent_name].get(
                    "param_config_agent", None
                )
                restore = agents[agent_name].get("restore", False)
                stochastic_policy = agents[agent_name].get(
                    "stochastic_policy", False
                )
                hyper_opt_algo = agents[agent_name].get("hyper_opt_algo", None)
                hyper_opt_enable = agents[agent_name].get(
                    "hyper_opt_enable", False
                )
                shared_policies = agents[agent_name].get(
                    "shared_policies", True
                )
                ray_algo = agents[agent_name].get("ray_algo", "ppo")
                ray_agent_class = (
                    RayAgentPPOLag if ray_algo == "ppo_lag" else RayAgent
                )
                agent = ray_agent_class(
                    env_creator=env_creator,
                    env_config=env_config,
                    debug_mode=DEBUG_RLLIB_LOCAL or agents[agent_name]["debug_mode"],
                    enable_masks=agents[agent_name]["enable_masks"],
                    param_config_mode=param_config_mode,
                    param_config_scenario=param_config_scenario,
                    param_config_agent=param_config_agent,
                    restore=restore,
                    stochastic_policy=stochastic_policy,
                    hyper_opt_algo=hyper_opt_algo,
                    hyper_opt_enable=hyper_opt_enable,
                    shared_policies=shared_policies,
                    number_rollout_workers=env_config[
                        "number_rollout_workers"
                    ],
                )
            number_episodes = (
                marl_comm_env.comm_env.max_number_episodes
                - env_config["initial_training_episode"]
            )
            steps_per_episode = marl_comm_env.comm_env.max_number_steps
            total_time_steps = (
                number_episodes
                * steps_per_episode
                * env_config["training_epochs"]
            )
            if agents[agent_name]["rl"]:
                if agents[agent_name]["train"]:
                    # Training
                    if enable_finetune:
                        print(
                            f"Fine-tuning model from Agent {agents[agent_name]['base_agent']} scenario {agents[agent_name]['base_scenario']} on {scenario} scenario"
                        )
                        agent.load(
                            agent_name=agents[agent_name]["base_agent"],
                            scenario=agents[agent_name]["base_scenario"],
                            method=agents[agents[agent_name]["base_agent"]][
                                "load_method"
                            ],
                            finetune=True,
                        )  # Loading base model
                    print(
                        f"Training {agent_name} on {scenario} scenario, number {scenario_number}"
                    )
                    train_ok = True
                    try:
                        agent.train(total_time_steps)
                    except Exception as exc:
                        train_ok = False
                        print(f"Training failed: {exc}")

            enable_test = agents[agent_name].get("test", True)
            enable_base_agent = agents[agent_name].get(
                "enable_base_agent", False
            )
            if enable_test and (not agents[agent_name]["train"] or train_ok):
                # Testing
                agent_load = (
                    agents[agent_name]["base_agent"]
                    if enable_base_agent
                    else env_config["agent"]
                )
                scenario_load = (
                    agents[agent_name]["base_scenario"]
                    if enable_base_agent
                    else scenario
                )
                if agents[agent_name]["rl"]:
                    agent.load(
                        agent_load,
                        scenario_load,
                        agents[agent_name]["load_method"],
                    )
                print(f"Testing {agent_name} on {scenario} scenario")
                total_test_steps = (
                    env_config["test_episodes"] * steps_per_episode
                )
                marl_comm_env.comm_env.max_number_episodes = (
                    env_config["initial_testing_episode"]
                    + env_config["test_episodes"]
                )
                marl_comm_env.comm_env.save_hist = (
                    True  # Save metrics for test
                )
                marl_comm_env.comm_env.enable_random_episodes = False
                obs, _ = marl_comm_env.reset(
                    seed=env_config["seed_test"],
                    options={
                        "initial_episode": env_config[
                            "initial_testing_episode"
                        ]
                    },
                )
                for step in tqdm(
                    np.arange(total_test_steps), desc="Testing..."
                ):
                    action = agent.step(obs)
                    obs, reward, terminated, truncated, info = marl_comm_env.step(action)  # type: ignore
                    if isinstance(terminated, dict):
                        terminated = terminated["__all__"]
                    assert isinstance(
                        terminated, bool
                    ), "Terminated must be a boolean"
                    if terminated:
                        obs, _ = marl_comm_env.reset()
            ray.shutdown()