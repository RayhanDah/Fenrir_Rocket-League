"""Symétrie bleu / orange du bot complet (rlgym_compat + ShadowSim + AttentionObs + acteur) sur un VRAI match.

On relit un journal de bot.py (paquets RLBot tick par tick), on le rejoue tel quel dans une instance du pipeline du bot
et, en miroir (terrain tourné de 180°, équipes échangées), dans une seconde instance. Chaque voiture doit voir la même
observation et choisir la même action dans les deux, à chaque décision (tous les 8 ticks).

    .venv-bot\\Scripts\\python scripts\\mirror_trace_check.py runs/s10_ppo_kaggle_s11/real_2026-11-24b/trace_v30160_necto.jsonl \\
        --model runs/s10_ppo_kaggle/pool/actor_0037780085008.pt
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "bot"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-ticks", type=int, default=20000)
    args = ap.parse_args()

    from rlbot import flat
    from rlgym_compat import GameState
    from rlgym_compat.common_values import BOOST_LOCATIONS

    from bot import Agent
    from rlagent.env.obs import AttentionObs
    from rlagent.env.shadow_sim import ShadowSim, init_rocketsim, patch_compat_cars

    init_rocketsim(ROOT / "collision_meshes")
    agent = Agent(ROOT / args.model, deterministic=True)
    pads = np.asarray(BOOST_LOCATIONS, dtype=np.float64)
    field = flat.FieldInfo(boost_pads=[flat.BoostPad(location=flat.Vector3(*map(float, p)),
                                                     is_full_boost=bool(p[2] > 72)) for p in pads], goals=[])
    v3 = lambda a: flat.Vector3(float(a[0]), float(a[1]), float(a[2]))
    mir = lambda a: [-a[0], -a[1], a[2]]

    def player(p, pid, mirror):
        pos, vel, ang = (mir(p["pos"]), mir(p["vel"]), mir(p["ang"])) if mirror else (p["pos"], p["vel"], p["ang"])
        pitch, yaw, roll = p["rot"]
        if mirror:
            yaw = yaw + math.pi if yaw <= 0 else yaw - math.pi
        li = p["in"]
        return flat.PlayerInfo(
            physics=flat.Physics(location=v3(pos), rotation=flat.Rotator(pitch, yaw, roll), velocity=v3(vel),
                                 angular_velocity=v3(ang)),
            score_info=flat.ScoreInfo(), hitbox=flat.BoxShape(118.0074, 84.19941, 36.15907),
            hitbox_offset=flat.Vector3(13.87566, 0, 20.75499), latest_touch=None, air_state=flat.AirState(p["air"]),
            dodge_timeout=p["dto"], demolished_timeout=p["demo"], team=(1 - p["team"]) if mirror else p["team"],
            boost=p["boost"], player_id=pid, name=f"p{pid}", has_jumped=p["hj"], has_double_jumped=p["hdj"],
            has_dodged=p["hd"], dodge_elapsed=p["de"],
            last_input=flat.ControllerState(throttle=li[0], steer=li[1], pitch=li[2], yaw=li[3], roll=li[4],
                                            jump=bool(li[5]), boost=bool(li[6]), handbrake=bool(li[7])))

    def packet(r, mirror):
        ps = [player(p, k + 1, mirror) for k, p in enumerate(r["p"])]
        ps.sort(key=lambda x: x.team)                       # ordre du jeu : bleu d'abord
        b = r.get("b") or [[0, 0, 92.75], [0, 0, 0], [0, 0, 0]]
        bp, bv, bw = (mir(b[0]), mir(b[1]), mir(b[2])) if mirror else b
        return flat.GamePacket(
            players=ps, balls=[flat.BallInfo(physics=flat.Physics(location=v3(bp), rotation=flat.Rotator(0, 0, 0),
                                                                  velocity=v3(bv), angular_velocity=v3(bw)),
                                             shape=flat.SphereShape(182.5))],
            teams=[flat.TeamInfo(team_index=0), flat.TeamInfo(team_index=1)],
            boost_pads=[flat.BoostPadState(is_active=True, timer=0.0) for _ in pads],
            match_info=flat.MatchInfo(seconds_elapsed=r["f"] / 120, match_phase=flat.MatchPhase(r["phase"]),
                                      frame_num=r["f"], world_gravity_z=-650.0, game_speed=1.0))

    class Pipe:
        def __init__(self):
            self.gs = GameState.create_compat_game_state(field_info=field)
            self.shadow = ShadowSim()
            self.obs = AttentionObs(ball_prediction=agent.ball_prediction, race_features=agent.race_features,
                                    boost_features=agent.boost_features)

        def step(self, pkt, decide):
            self.gs.update(pkt)
            patch_compat_cars(self.gs, pkt, self.shadow.update(pkt))
            if not decide:
                return None
            ids = list(self.gs.cars.keys())
            return self.obs.build_obs(ids, self.gs, {})

    a, b = Pipe(), Pipe()
    n, n_diff, n_act, worst = 0, 0, 0, 0.0
    per_index = None
    first_bad = []
    with open(ROOT / args.trace, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if "p" not in r or len(r["p"]) != 2:
                continue
            n += 1
            if n > args.max_ticks:
                break
            decide = n % 8 == 0 and r["phase"] in (2, 3)
            o1, o2 = a.step(packet(r, False), decide), b.step(packet(r, True), decide)
            if not decide:
                continue
            for pid in (1, 2):
                d = np.abs(np.asarray(o1[pid]) - np.asarray(o2[pid]))
                per_index = d if per_index is None else np.maximum(per_index, d)
                worst = max(worst, float(d.max()))
                bad = d.max() > 1e-3
                n_diff += int(bad)
                diff_act = agent.act(o1[pid])[0] != agent.act(o2[pid])[0]
                n_act += int(diff_act)
                if bad and len(first_bad) < 5:
                    first_bad.append((r["f"], pid, [int(i) for i in np.nonzero(d > 1e-3)[0][:12]]))
    tot = max(1, n_diff + (0 if per_index is None else 0))
    decisions = 2 * (sum(1 for _ in range(0)) or 1)
    print(f"ticks lus {n}")
    print(f"écart max {worst:.4g} ; observations en écart > 1e-3 : {n_diff} ; actions argmax différentes : {n_act}")
    if per_index is not None:
        idx = np.nonzero(per_index > 1e-3)[0]
        print("indices en écart :", ", ".join(f"{i}:{per_index[i]:.3g}" for i in idx[:60]))
    print("premiers écarts (frame, voiture, indices) :", first_bad)


if __name__ == "__main__":
    main()
