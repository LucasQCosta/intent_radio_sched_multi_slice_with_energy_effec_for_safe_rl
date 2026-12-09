from copy import deepcopy
from typing import Optional, Union

import numpy as np

from agents.energ_effic_ib_sched import energy_efficiency_IBSched
from agents.common import calculate_cost_no_mask


class energy_efficiency_IBSchedPPOLag(energy_efficiency_IBSched):
    def action_format(self, action_ori):
        return super().action_format(
            action_ori,
            fixed_intra="rr",
        )

    def calculate_cost(
        self,
        obs_space: dict,
        formatted_obs: Optional[Union[np.ndarray, dict]] = None,
        alpha: float = 0.8,
    ) -> float:
        tmp_last_formatted_obs = deepcopy(
            self.last_formatted_obs
        )

        tmp_last_formatted_obs["player_0"][
            "observations"
        ] = self.unsort_slices(
            tmp_last_formatted_obs["player_0"]["observations"],
            self.sorted_slices,
            self.max_number_slices,
            self.var_obs_inter_slice,
        )

        return calculate_cost_no_mask(
            last_formatted_obs=tmp_last_formatted_obs,
            last_unformatted_obs=self.last_unformatted_obs,
            var_obs_per_slice=self.var_obs_inter_slice,
        )

    