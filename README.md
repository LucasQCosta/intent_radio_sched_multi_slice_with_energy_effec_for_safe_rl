# Energy-Efficient Intent-Based Radio Scheduling for RAN Slicing Using Safe Reinforcement Learning

Code implementation for the paper **"Energy-Efficient Intent-Based Radio Scheduling for RAN Slicing Using Safe Reinforcement Learning"** (Costa et al., 2026). This repository extends the intent-based RAN slicing radio resource scheduler with **energy-efficient scheduling** and **Safe Reinforcement Learning (PPO-Lagrangian)** to jointly optimize Resource Block (RB) efficiency while enforcing slice QoS/intent constraints.

It uses a Python-based radio resource scheduler simulation built on [sixg_radio_mgmt](https://github.com/lasseufpa/sixg_radio_mgmt), channel generation via [QuaDRiGa](https://quadriga-channel-model.de/), Safe RL / MARL training via [Ray RLlib](https://docs.ray.io/en/latest/rllib/index.html), and [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) for baseline RL agents.

## Key Features

- **Safe RL with PPO-Lagrangian (`PPO-Lag`)**: Implements a Constrained MDP (CMDP) scheduler via `RayAgentPPOLag` (`agents/ray_agent_ppo_lag.py`) and `energy_efficiency_IBSchedPPOLag` (`agents/energ_effic_ib_sched_ppo_lag.py`), optimizing energy efficiency while constraining QoS/intent violations through a learned Lagrange multiplier.
- **Energy-Efficient Reward & QoS Cost Formulation**: Incorporates an RB-usage efficiency term in the inter-slice reward (`calculate_reward_no_mask` in `agents/common.py`) alongside a dedicated QoS cost signal (`calculate_cost_no_mask`) excluding the RB efficiency term.
- **Independent Cost Critic Architecture**: Extends `TorchActionMaskModel` (`agents/action_mask_model.py`) with a dedicated cost value network (`cost_internal_model`) in addition to the policy and reward critic.
- **Energy-Aware Baseline Agent**: Includes `energy_efficiency_IBSched` (`agents/energ_effic_ib_sched.py`) for energy-efficient intent-based scheduling without Lagrangian constraints, plus fixed intra-slice scheduling options (e.g., Round Robin).
- **Flexible Simulation & Debugging**: `simu.py` supports configuring PPO-Lag parameters (`cost_limit`, `lambda_lr`, `use_cost_threshold`, `cost_gamma`, `cost_lambda`, `cost_vf_loss_coeff`, `normalize_lagrangian_advantage`), running specific scenario subsets via `scenario_ids`, and enabling local RLlib debugging via `RLLIB_DEBUG_LOCAL=1`.
- **Extended Evaluation & Visualization**: `results/gen_results.py` adds per-slice PRB allocation analysis (`slice_prbs`, stacked PRB bar charts) and energy-efficiency evaluation plots across scenarios.

## Requirements

- Python 3.10
- `pipenv`

## Cloning

Remember to clone the repository along with its submodule (`mult_slice_channel_generation`; `sixg_radio_mgmt` is included directly in this repository with Safe RL cost support):

```bash
git clone --recursive git@github.com:LucasQCosta/intent_radio_sched_multi_slice_with_energy_effec_for_safe_rl.git
```

Or via HTTPS:

```bash
git clone --recursive https://github.com/LucasQCosta/intent_radio_sched_multi_slice_with_energy_effec_for_safe_rl.git
```

## Install the Virtual Environment

Use `pipenv` to create a virtual environment with all required dependencies:

- Install dependencies: `pipenv install`
- Activate the environment: `pipenv shell`

## <a name="generate_data"></a>Generating Pre-training Data

Before running the RL simulation, you need two datasets: the network scenarios (defining active slices, slice types, number of UEs, etc.) and the UE channels. To save time, you can skip this section and download the pre-computed datasets in the [next section](#precomputed).

### Generating Network Scenarios

Run `pipenv run python gen_assoc_mult_slice.py` to generate the network scenarios (associations) for each RL episode. This information is used by both the radio resource scheduler simulation and channel generation. After completion, `associations/data` will contain the `mult_slice` scenario files.

### Generating Channel Data

We use the [QuaDRiGa](https://quadriga-channel-model.de/) channel simulator to generate UE channel data from the network scenarios. You need MATLAB or Octave with the QuaDRiGa module installed (see the [QuaDRiGa repository](https://github.com/fraunhoferhhi/QuaDRiGa) for installation instructions; this work used MATLAB and QuaDRiGa v2.6.1).

Open `mult_slice_channel_generation` in MATLAB/Octave and run `simu.m`. Once finished, `mult_slice_channel_generation/results/` will contain the channel data for each UE and network scenario.

## <a name="precomputed"></a>Download Pre-computed Data for Network Scenarios and Channels

Follow this section only if you skipped [Generating Pre-training Data](#generate_data):

1. Download the channel dataset from [this link](https://nextcloud.lasseufpa.org/s/CXKz5fK8LmyDtR6) and extract it into `mult_slice_channel_generation/results` so that `mult_slice_channel_generation/results/mult_slice` exists.
2. Download the network scenarios (association) dataset from [this link](https://nextcloud.lasseufpa.org/s/Y9CGsR8GHpHPdbX) and extract it into `associations/` so that `associations/data/mult_slice` exists.

## Running the Radio Resource Scheduler + Safe RL Simulation

From the root directory of the repository, `simu.py` runs training and/or testing for the configured scenarios and agents:

- `mult_slice_seq`: trains and tests the agent per specific network scenario.
- `mult_slice`: trains and tests the agent across different network scenarios.
- `finetune_mult_slice_seq`: fine-tuning evaluation across scenarios.

Execute the simulation with:

```bash
pipenv run python simu.py
```

For local single-process RLlib debugging, set:

```bash
RLLIB_DEBUG_LOCAL=1 pipenv run python simu.py
```

You can customize the active scenarios, agents (`energy_efficiency_IBSchedPPOLag`, `energy_efficiency_IBSched`, `IBSched`, baselines), train/test flags, and PPO-Lagrangian hyperparameters (`cost_limit`, `lambda_lr`, `cost_gamma`, `cost_lambda`, etc.) in `scenarios`, `agents`, and `env_config_scenarios` at the top of `simu.py`.

Simulation outputs are stored in:
- `hist/`: test episode histories generated after evaluation.
- `ray_results/`: Ray RLlib training/evaluation logs and checkpoints.
- `tensorboard-logs/`: training and evaluation logs for Stable-Baselines3 baselines.

## Generating Results

Run:

```bash
pipenv run python results/gen_results.py
```

This generates performance, intent-fulfillment, energy-efficiency, and per-slice PRB allocation figures for the evaluated scenarios inside `results/`.

## Contributing to This Repo

- Activate pre-commit hooks for [black](https://github.com/psf/black), [flake8](https://gitlab.com/pycqa/flake8), [isort](https://github.com/timothycrosley/isort), and [Pyright](https://github.com/microsoft/pyright) by running `pre-commit install` inside the virtual environment.

## Cite This Project

If you use this code in your research, please cite:

```bibtex
@misc{costa2026energyefficient,
    title={Energy-Efficient Intent-Based Radio Scheduling for RAN Slicing Using Safe Reinforcement Learning},
    author={Lucas Queiroz Costa and Cleverson Veloso Nahum and Kleber Vieira Cardoso and Cristiano Both and Andrey Silva and Silvia Lins and Salvatore D'Oro and Aldebaro Klautau},
    year={2026},
    eprint={XXXX.XXXXX},
    archivePrefix={arXiv},
    primaryClass={cs.NI}
}
```