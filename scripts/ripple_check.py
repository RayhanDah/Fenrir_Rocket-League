"""Fidélité de l'adaptateur Ripple (`rlagent/opponents/ripple.py`) au vrai bot (clone dist/opponents/Ripple).

    .venv\\Scripts\\python scripts/ripple_check.py dump --steps 1500        # parties A vs Ripple (argmax), chaque décision
    .venv-bot\\Scripts\\python scripts/ripple_check.py compare             # code du clone sur paquets RLBot équivalents

`dump` (venv d'entraînement) joue A contre Ripple en RocketSim (Ripple bleu puis orange), en mode argmax sans kickoff
échantillonné, et note chaque décision de Ripple (tous les 4 ticks : l'état, l'observation, l'action choisie et la
commande appliquée). `compare` (venv du bot : rlbot + rlgym_compat + onnxruntime) refait des `GamePacket` RLBot avec
ces états, les passe à `V1GameState(tick_skip=4)` puis à la boucle de `src/bot.py` du clone (RippleObs, file
d'actions, modèle ONNX en argmax), en rejouant les mêmes choix pour garder les files alignées, et mesure l'écart
d'observation, l'accord des actions et des commandes appliquées. Résumé : dist/opponents/ripple_check.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist" / "opponents"
OBS_NAMES = ("main", "others", "ball", "actions", "boosts")


def car_row(c):
    return [c.team_num, *c.physics.position, *c.physics.linear_velocity, *c.physics.angular_velocity,
            *c.physics.euler_angles, c.boost_amount, c.on_ground, c.is_jumping, c.has_jumped, c.has_double_jumped,
            c.has_flipped, c.is_flipping, c.air_time_since_jump, c.flip_time, c.demo_respawn_timer, c.jump_time]


def dump(args) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "scripts"))
    import style_audit as sa
    import torch

    from rlagent.opponents.necto import pad_locations_of
    from rlagent.opponents.ripple import RippleOpponent
    sa.setup(args.config)
    env = sa._env
    ours = sa.actor(args.a)
    bot = RippleOpponent(mode="deterministic", stochastic_kickoffs=False, seed=0)
    engine = env.transition_engine
    engine.snapshot_tick = bot.mid_tick
    rec = {k: [] for k in ("ball", "cars", "pads", "me", "start", "game", "chosen", "applied", "tick",
                           *[f"obs_{n}" for n in OBS_NAMES])}
    for game, team in enumerate((0, 1)):
        bot.new_game(pad_locations_of(env))
        bot.trace = []
        obs = env.reset()
        bot.on_reset(env.state)
        for _ in range(args.steps):
            s = env.state
            agents = list(s.cars)
            me = [a for a in agents if s.cars[a].team_num == team]
            bot.mid_state = engine.snapshot
            actions = bot.act(me, s)
            for ag in agents:
                if ag not in me:
                    x = torch.as_tensor(obs[ag][None], dtype=torch.float32)
                    with torch.no_grad():
                        actions[ag] = np.array([int(ours.act(x, deterministic=True)[0][0])])
            obs, _, term, trunc = env.step(actions)
            if any(term.values()) or any(trunc.values()):
                bot.on_episode_end(env.state)
                obs = env.reset()
                bot.on_reset(env.state)
        for t in bot.trace:
            st = t["state"]
            rec["ball"].append(np.concatenate([st.ball.position, st.ball.linear_velocity, st.ball.angular_velocity]))
            rec["cars"].append([car_row(st.cars[a]) for a in st.cars])
            rec["pads"].append(np.array(st.boost_pad_timers))
            rec["me"].append([list(st.cars).index(a) for a in t["controlled"]])
            rec["start"].append(t["start"])
            rec["game"].append(game)
            rec["chosen"].append(t["chosen"])
            rec["applied"].append(t["applied"])
            rec["tick"].append(t["tick"])
            for n, x in zip(OBS_NAMES, t["obs"]):
                rec[f"obs_{n}"].append(x)
    out = {k: np.array(v) for k, v in rec.items()}
    out["pad_locations"] = pad_locations_of(env)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out)
    ticks = out["tick"]
    gaps = np.diff(ticks)[~out["start"][1:]]
    print(f"{len(ticks)} décisions -> {args.out} ; écart entre décisions (hors remises en jeu) : "
          f"{sorted(set(gaps.tolist()))}")


def compare(args) -> None:
    sys.path.insert(0, str(OUT / "Ripple" / "src"))
    from act import RippleAction
    from agent import Agent
    from obs import RippleObs
    from rlbot import flat
    from rlgym_compat import V1GameState
    from variants import VARIANTS, model_paths
    with np.load(args.dump) as z:
        d = {k: z[k] for k in z.files}
    pads = d["pad_locations"]
    # ordre RLBot des pads = ordre BOOST_LOCATIONS du clone (trié) : on reconstruit le paquet dans cet ordre
    from obs import BOOST_LOCATIONS
    order = [int(np.argmin(np.abs(pads[:, :2] - loc[:2]).max(axis=1))) for loc in BOOST_LOCATIONS]
    field = flat.FieldInfo(boost_pads=[flat.BoostPad(location=flat.Vector3(*pads[j]), is_full_boost=bool(pads[j][2] > 72))
                                       for j in order], goals=[])
    agent = Agent(model_paths(VARIANTS["v1.1"], "onnx")[0], mode="deterministic")
    v3 = lambda a: flat.Vector3(float(a[0]), float(a[1]), float(a[2]))

    def packet(i: int, frame: int):
        players = []
        for k, c in enumerate(d["cars"][i]):
            (team, px, py, pz, vx, vy, vz, wx, wy, wz, pitch, yaw, roll, boost, ground, _jumping, jumped, dj, flipped,
             flipping, air_t, flip_t, demo, _jt) = c
            air = flat.AirState.OnGround if ground else (flat.AirState.Dodging if flipping else flat.AirState.InAir)
            players.append(flat.PlayerInfo(
                physics=flat.Physics(location=v3((px, py, pz)), rotation=flat.Rotator(float(pitch), float(yaw),
                                                                                      float(roll)),
                                     velocity=v3((vx, vy, vz)), angular_velocity=v3((wx, wy, wz))),
                score_info=flat.ScoreInfo(), hitbox=flat.BoxShape(118.0074, 84.19941, 36.15907),
                hitbox_offset=flat.Vector3(13.87566, 0, 20.75499), latest_touch=None, air_state=air,
                dodge_timeout=float(1.25 - air_t) if (jumped and not ground) else -1.0,
                demolished_timeout=float(demo) if demo > 0 else -1.0, team=int(team), boost=float(boost),
                player_id=k + 1, name=f"p{k}", has_jumped=bool(jumped), has_double_jumped=bool(dj),
                has_dodged=bool(flipped), dodge_elapsed=float(flip_t), last_input=flat.ControllerState()))
        b = d["ball"][i]
        ball = flat.BallInfo(physics=flat.Physics(location=v3(b[0:3]), rotation=flat.Rotator(0, 0, 0),
                                                  velocity=v3(b[3:6]), angular_velocity=v3(b[6:9])),
                             shape=flat.SphereShape(182.5))
        return flat.GamePacket(
            players=players, balls=[ball], teams=[flat.TeamInfo(team_index=0), flat.TeamInfo(team_index=1)],
            boost_pads=[flat.BoostPadState(is_active=bool(d["pads"][i][j] == 0), timer=float(d["pads"][i][j]))
                        for j in order],
            match_info=flat.MatchInfo(seconds_elapsed=frame / 120, match_phase=flat.MatchPhase.Active,
                                      frame_num=frame, world_gravity_z=-650.0, game_speed=1.0))

    n = len(d["tick"])
    diffs = {k: [] for k in OBS_NAMES}
    agree, applied_ok = [], []
    gs = queue = builder = parser = actions = None
    frame = 1000
    for i in range(n):
        if i % 1000 == 0:
            print(f"{i}/{n}", flush=True)
        me = [int(x) for x in d["me"][i]]
        if d["start"][i]:                       # bot.py reset() (nouvelle remise en jeu)
            gs = V1GameState(field, tick_skip=4)
            frame += 400
        else:
            frame += 4
        gs.update(packet(i, frame))
        ctrl = [gs.players[k] for k in me]
        ids = {p.player_id for p in ctrl}
        gs.players = ctrl + [p for p in gs.players if p.player_id not in ids]
        if d["start"][i]:
            queue = np.zeros((6, len(me), 8))
            builder, parser = RippleObs(queue), RippleAction(queue)
            builder.reset(gs)
            actions = np.nan_to_num(queue[-1], nan=0.0).copy()
        builder.pre_step(gs, len(me), elapsed_ticks=4)
        builder.prev_prev_actions[:len(me)] = actions
        for name, ref in zip(OBS_NAMES, builder.current_obs):
            diffs[name].append(float(np.abs(ref - d[f"obs_{name}"][i]).max()))
        ref_choice = agent.act(builder.current_obs)
        agree.append(np.array_equal(np.asarray(ref_choice).reshape(-1), d["chosen"][i].reshape(-1)))
        actions = parser.parse_actions(d["chosen"][i], gs)          # mêmes choix : files alignées
        applied_ok.append(bool(np.allclose(actions, d["applied"][i])))
    worst = {k: float(np.max(v)) for k, v in diffs.items()}
    pct = {k: float(100 * np.mean(np.array(v) > 1e-3)) for k, v in diffs.items()}
    ok = np.all([np.array(diffs[k]) < 1e-3 for k in OBS_NAMES], axis=0)
    res = {"decisions": n, "obs_max": max(worst.values()), "ecart_max_par_bloc": worst,
           "decisions_ecart_%_par_bloc": pct, "obs_identique_%": float(100 * ok.mean()),
           "actions_identiques_%": float(100 * np.mean(agree)),
           "commandes_identiques_%": float(100 * np.mean(applied_ok))}
    print(json.dumps(res, indent=1))
    (OUT / "ripple_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"-> {OUT / 'ripple_check.json'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("dump")
    p.add_argument("--a", default=str(ROOT / "runs/s10_ppo_kaggle/best_actor.pt"))
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--config", default=str(ROOT / "runs/s10_ppo_kaggle/config.yaml"))
    p.add_argument("--out", default=str(OUT / "ripple_check.npz"))
    p = sub.add_parser("compare")
    p.add_argument("--dump", default=str(OUT / "ripple_check.npz"))
    args = ap.parse_args()
    dump(args) if args.cmd == "dump" else compare(args)


if __name__ == "__main__":
    main()
