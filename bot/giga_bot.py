"""Bot RLBot v5 qui fait jouer un bot GigaLearnCPP (Kira, Chronos, Rain) dans le VRAI jeu avec nos adaptateurs Python
(src/rlagent/opponents/gigalearn.py), pour choisir son beta (le bot natif joue en argmax et doit être compilé).

Usage (run_command) : python giga_bot.py <bot>[:beta]   p. ex. `kira:0.2`, `chronos:0.2`.
Même wrapper rlgym-rlbot et même copie RocketSim (shadow_sim) que bot.py. ⚠️ Hors ligne uniquement.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from rlgym.api import ActionParser, ObsBuilder  # noqa: E402
from rlgym_compat.common_values import BOOST_LOCATIONS  # noqa: E402
from rlgym_rlbot import RLGymBot, RLGymBotConfig  # noqa: E402

from rlagent.env.shadow_sim import ShadowSim, init_rocketsim, patch_compat_cars  # noqa: E402
from rlagent.opponents.gigalearn import GigaLearnOpponent  # noqa: E402


class StateObs(ObsBuilder):
    """L'« observation » est l'état lui-même : l'adaptateur construit l'obs du bot."""

    def __init__(self, opp: GigaLearnOpponent):
        self.opp = opp

    def get_obs_space(self, agent):
        return None

    def reset(self, agents, initial_state, shared_info):
        self.opp.new_game(np.asarray(BOOST_LOCATIONS, dtype=np.float64))

    def build_obs(self, agents, state, shared_info):
        return {a: state for a in agents}


class RowsParser(ActionParser):
    """L'action est déjà le tableau (8, 8) de commandes par tick renvoyé par l'adaptateur."""

    def get_action_space(self, agent):
        return None

    def reset(self, agents, initial_state, shared_info):
        pass

    def parse_actions(self, actions, state, shared_info):
        return {a: np.asarray(v, dtype=np.float32) for a, v in actions.items()}


class GigaBot(RLGymBot):
    def __init__(self):
        torch.set_num_threads(1)
        spec = sys.argv[1] if len(sys.argv) > 1 else "kira"
        self.opp = GigaLearnOpponent.from_spec(spec, seed=int.from_bytes(os.urandom(4), "little"))
        super().__init__(obs_builder=StateObs(self.opp), action_parser=RowsParser(),
                         default_agent_id=f"ensisa/giga/{spec.split(':')[0]}", config=RLGymBotConfig())

    def initialize(self):
        super().initialize()
        if os.environ.get("RLAGENT_NO_SHADOW") == "1":
            return
        init_rocketsim(HERE.parent / "collision_meshes")
        shadow = ShadowSim()
        cls = type(self.latest_game_state)
        update = cls.update

        def wrapped(gs, packet, extra_info=None):
            update(gs, packet, extra_info)
            if gs is self.latest_game_state:
                patch_compat_cars(gs, packet, shadow.update(packet))

        cls.update = wrapped

    def get_action(self, obs, game_state, packet):
        agent = self.player_id
        return self.opp.act([agent], game_state)[agent]


if __name__ == "__main__":
    GigaBot().run()
