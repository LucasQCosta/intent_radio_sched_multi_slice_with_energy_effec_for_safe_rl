from collections.abc import Mapping

import torch
import torch.nn as nn
from gymnasium.spaces import Dict

from ray.rllib.models.torch.fcnet import (
    FullyConnectedNetwork as TorchFC,
)
from ray.rllib.models.torch.torch_modelv2 import (
    TorchModelV2,
)

class TorchActionMaskModel(TorchModelV2, nn.Module):
    """
    Modelo com action mask, crítico de reward e crítico de custo.
    """

    def __init__(
        self,
        obs_space,
        action_space,
        num_outputs,
        model_config,
        name,
        **kwargs,
    ):
        TorchModelV2.__init__(
            self,
            obs_space,
            action_space,
            num_outputs,
            model_config,
            name,
            **kwargs,
        )
        nn.Module.__init__(self)

        if hasattr(obs_space, "original_space"):
            tmp_obs_space = obs_space.original_space
        else:
            tmp_obs_space = obs_space

        observation_space = tmp_obs_space["observations"]

        # Política e crítico de reward.
        self.internal_model = TorchFC(
            observation_space,
            action_space,
            num_outputs,
            model_config,
            name + "_internal",
        )

        # Crítico independente de custo.
        self.cost_internal_model = TorchFC(
            observation_space,
            action_space,
            1,
            model_config,
            name + "_cost_internal",
        )

    def forward(
        self,
        input_dict,
        state,
        seq_lens,
    ):
        action_mask = input_dict["obs"]["action_mask"]
        observations = input_dict["obs"]["observations"]

        action_mask_sorted = torch.zeros_like(
            action_mask
        )

        active_slices = int(
            torch.sum(action_mask[0]).item()
        )

        if active_slices > 0:
            action_mask_sorted[
                :, -active_slices:
            ] = 1

        # Política e crítico de reward.
        logits, _ = self.internal_model(
            {"obs": observations},
            state,
            seq_lens,
        )

        # O forward precisa ser executado para que
        # cost_value_function() tenha as features atuais.
        self.cost_internal_model(
            {"obs": observations},
            state,
            seq_lens,
        )

        expanded_logits = torch.cat(
            (
                logits,
                action_mask_sorted,
            ),
            dim=1,
        )

        return expanded_logits, state

    def value_function(self):
        """
        Estimativa do retorno de reward V_r(s).
        """
        return (
            self.internal_model
            .value_function()
            .reshape(-1)
        )

    def cost_value_function(self):
        """
        Estimativa do retorno de custo V_c(s).
        """
        return (
            self.cost_internal_model
            .value_function()
            .reshape(-1)
        )


class TorchCostCriticModel(TorchModelV2, nn.Module):
    """
    Modelo sem action masking, mas compatível com a observação
    Dict produzida pelo ambiente.

    Contém:
        - cabeça da política;
        - crítico de reward;
        - crítico de custo.
    """

    def __init__(
        self,
        obs_space,
        action_space,
        num_outputs,
        model_config,
        name,
        **kwargs,
    ):
        TorchModelV2.__init__(
            self,
            obs_space,
            action_space,
            num_outputs,
            model_config,
            name,
            **kwargs,
        )
        nn.Module.__init__(self)

        # O ambiente sempre retorna uma observação Dict:
        #
        # {
        #     "observations": Box(...),
        #     "action_mask": Box(...),
        # }
        #
        # Mesmo quando enable_masks=False.
        if hasattr(obs_space, "original_space"):
            tmp_obs_space = obs_space.original_space
        else:
            tmp_obs_space = obs_space

        if isinstance(tmp_obs_space, Dict):
            network_obs_space = tmp_obs_space["observations"]
        else:
            network_obs_space = tmp_obs_space

        # Política e crítico de reward.
        self.internal_model = TorchFC(
            network_obs_space,
            action_space,
            num_outputs,
            model_config,
            name + "_internal",
        )

        # Crítico independente de custo.
        self.cost_internal_model = TorchFC(
            network_obs_space,
            action_space,
            1,
            model_config,
            name + "_cost_internal",
        )

    @staticmethod
    def _extract_observations(input_dict):
        """
        Extrai somente o vetor numérico da observação.

        Ignora action_mask quando o experimento está no modo
        enable_masks=False.
        """

        observations = input_dict["obs"]

        if isinstance(observations, Mapping):
            if "observations" not in observations:
                raise KeyError(
                    "The observation dictionary does not contain "
                    "the key 'observations'."
                )

            observations = observations["observations"]

        return observations

    def forward(
        self,
        input_dict,
        state,
        seq_lens,
    ):
        observations = self._extract_observations(
            input_dict
        )

        # O TorchFC precisa receber um tensor em obs/obs_flat,
        # e não o OrderedDict completo.
        internal_input = {
            "obs": observations,
            "obs_flat": observations,
        }

        # Política e crítico de reward.
        logits, new_state = self.internal_model(
            internal_input,
            state,
            seq_lens,
        )

        # Executa o forward do crítico de custo para atualizar
        # os valores usados por cost_value_function().
        self.cost_internal_model(
            internal_input,
            state,
            seq_lens,
        )

        return logits, new_state

    def value_function(self):
        """
        Estimativa do retorno de reward V_r(s).
        """
        return (
            self.internal_model
            .value_function()
            .reshape(-1)
        )

    def cost_value_function(self):
        """
        Estimativa do retorno de custo V_c(s).
        """
        return (
            self.cost_internal_model
            .value_function()
            .reshape(-1)
        )