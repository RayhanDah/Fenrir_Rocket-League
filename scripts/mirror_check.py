"""Symétrie bleu / orange du chemin d'observation du VRAI jeu (paquet RLBot → rlgym_compat → AttentionObs → acteur).

Pour un état S (paquet RLBot fabriqué), on construit son miroir S' : terrain tourné de 180° autour de Z, équipes
échangées, pads renumérotés. Une voiture bleue dans S et la même voiture, devenue orange, dans S' doivent voir
exactement la même observation et choisir la même action. Les voitures restent dans l'ordre du jeu (bleu en premier).

    .venv-bot\\Scripts\\python scripts\\mirror_check.py --model runs/s10_ppo_kaggle/pool/actor_0037780085008.pt
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "bot"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--states", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from rlbot import flat
    from rlgym_compat import GameState
    from rlgym_compat.common_values import BOOST_LOCATIONS

    from bot import Agent
    from rlagent.env.obs import AttentionObs

    agent = Agent(ROOT / args.model, deterministic=True)
    builder = AttentionObs(ball_prediction=agent.ball_prediction, race_features=agent.race_features,
                           boost_features=agent.boost_features)
    pads = np.asarray(BOOST_LOCATIONS, dtype=np.float64)
    rot = pads * np.array([-1.0, -1.0, 1.0])
    mirror_pad = [int(np.argmin(np.abs(pads[:, :2] - r[:2]).sum(axis=1))) for r in rot]
    field = flat.FieldInfo(boost_pads=[flat.BoostPad(location=flat.Vector3(*map(float, p)),
                                                     is_full_boost=bool(p[2] > 72)) for p in pads], goals=[])
    v3 = lambda a: flat.Vector3(float(a[0]), float(a[1]), float(a[2]))
    rng = np.random.default_rng(args.seed)

    def random_car():
        ground = rng.random() < 0.6
        pos = [rng.uniform(-3800, 3800), rng.uniform(-4800, 4800), 17.0 if ground else rng.uniform(60, 1800)]
        return {"pos": pos, "vel": list(rng.uniform(-1500, 1500, 3) * [1, 1, 0 if ground else 1]),
                "ang": list(rng.uniform(-4, 4, 3)), "pitch": 0.0 if ground else rng.uniform(-1.5, 1.5),
                "yaw": rng.uniform(-math.pi, math.pi), "roll": 0.0 if ground else rng.uniform(-3, 3),
                "boost": float(rng.uniform(0, 100)), "ground": ground, "jumped": (not ground) and rng.random() < 0.7,
                "dj": False, "flipped": False}

    def mirrored(c):
        m = dict(c)
        m["pos"] = [-c["pos"][0], -c["pos"][1], c["pos"][2]]
        m["vel"] = [-c["vel"][0], -c["vel"][1], c["vel"][2]]
        m["ang"] = [-c["ang"][0], -c["ang"][1], c["ang"][2]]
        y = c["yaw"] + math.pi
        m["yaw"] = y - 2 * math.pi if y > math.pi else y
        return m

    def player(c, team, pid):
        air = flat.AirState.OnGround if c["ground"] else flat.AirState.InAir
        return flat.PlayerInfo(
            physics=flat.Physics(location=v3(c["pos"]), rotation=flat.Rotator(c["pitch"], c["yaw"], c["roll"]),
                                 velocity=v3(c["vel"]), angular_velocity=v3(c["ang"])),
            score_info=flat.ScoreInfo(), hitbox=flat.BoxShape(118.0074, 84.19941, 36.15907),
            hitbox_offset=flat.Vector3(13.87566, 0, 20.75499), latest_touch=None, air_state=air,
            dodge_timeout=0.8 if c["jumped"] else -1.0, demolished_timeout=-1.0, team=team, boost=c["boost"],
            player_id=pid, name=f"p{pid}", has_jumped=c["jumped"], has_double_jumped=c["dj"],
            has_dodged=c["flipped"], dodge_elapsed=0.0, last_input=flat.ControllerState())

    def packet(cars_blue_first, ball, timers, frame):
        bp, bv, bw = ball
        return flat.GamePacket(
            players=cars_blue_first,
            balls=[flat.BallInfo(physics=flat.Physics(location=v3(bp), rotation=flat.Rotator(0, 0, 0),
                                                      velocity=v3(bv), angular_velocity=v3(bw)),
                                 shape=flat.SphereShape(182.5))],
            teams=[flat.TeamInfo(team_index=0), flat.TeamInfo(team_index=1)],
            boost_pads=[flat.BoostPadState(is_active=bool(t == 0), timer=float(t)) for t in timers],
            match_info=flat.MatchInfo(seconds_elapsed=frame / 120, match_phase=flat.MatchPhase.Active,
                                      frame_num=frame, world_gravity_z=-650.0, game_speed=1.0))

    def obs_of(pkt):
        gs = GameState.create_compat_game_state(field_info=field)
        gs.update(pkt)
        gs.update(packet(list(pkt.players), (
            [pkt.balls[0].physics.location.x, pkt.balls[0].physics.location.y, pkt.balls[0].physics.location.z],
            [pkt.balls[0].physics.velocity.x, pkt.balls[0].physics.velocity.y, pkt.balls[0].physics.velocity.z],
            [pkt.balls[0].physics.angular_velocity.x, pkt.balls[0].physics.angular_velocity.y,
             pkt.balls[0].physics.angular_velocity.z]), [b.timer for b in pkt.boost_pads],
            pkt.match_info.frame_num + 8))
        agents = list(gs.cars.keys())
        builder.reset(agents, gs, {})
        return builder.build_obs(agents, gs, {})

    worst, n_diff, n_act = 0.0, 0, 0
    per_index = np.zeros(0)
    for _ in range(args.states):
        a, b = random_car(), random_car()            # a : bleu (player_id 1), b : orange (player_id 2)
        ball = (list(rng.uniform([-3500, -4500, 100], [3500, 4500, 1500])), list(rng.uniform(-2000, 2000, 3)),
                list(rng.uniform(-5, 5, 3)))
        timers = [float(rng.choice([0.0, rng.uniform(0, 10)])) for _ in range(len(pads))]
        p1 = packet([player(a, 0, 1), player(b, 1, 2)], ball, timers, 1000)
        mball = ([-ball[0][0], -ball[0][1], ball[0][2]], [-ball[1][0], -ball[1][1], ball[1][2]],
                 [-ball[2][0], -ball[2][1], ball[2][2]])
        mtimers = [timers[mirror_pad[i]] for i in range(len(pads))]
        # miroir : b devient bleu, a devient orange ; ordre du jeu = bleu d'abord
        p2 = packet([player(mirrored(b), 0, 2), player(mirrored(a), 1, 1)], mball, mtimers, 1000)
        o1, o2 = obs_of(p1), obs_of(p2)
        for pid in (1, 2):
            d = np.abs(np.asarray(o1[pid]) - np.asarray(o2[pid]))
            if per_index.size == 0:
                per_index = np.zeros(d.size)
            per_index = np.maximum(per_index, d)
            worst = max(worst, float(d.max()))
            n_diff += int(d.max() > 1e-3)
            n_act += int(agent.act(o1[pid])[0] != agent.act(o2[pid])[0])
    tot = 2 * args.states
    print(f"observations : {tot} comparées, écart max {worst:.4g}, {100 * n_diff / tot:.2f} % avec un écart > 1e-3")
    print(f"actions argmax différentes : {100 * n_act / tot:.2f} %")
    bad = np.nonzero(per_index > 1e-3)[0]
    if bad.size:
        print("indices d'observation en écart (index : écart max) :")
        print(", ".join(f"{i}: {per_index[i]:.3g}" for i in bad[:80]))


if __name__ == "__main__":
    main()
