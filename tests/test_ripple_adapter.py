"""Adaptateur Ripple : moteur à état intermédiaire, cadence de 4 ticks, ordre des pads, bandit, spec.
La fidélité à l'observation du clone est mesurée par scripts/ripple_check.py (100 % le 05/12)."""
import numpy as np
import pytest

rs = pytest.importorskip("RocketSim")

from rlagent.config import load_config  # noqa: E402
from rlagent.env.factory import MeshesMissingError, build_env  # noqa: E402
from rlagent.opponents.ripple import (MODES, RIPPLE_DIR, ModeBandit, is_ripple_spec, model_paths,  # noqa: E402
                                      pad_order)

HAS_RIPPLE = model_paths()[0].exists() and (RIPPLE_DIR / "src" / "obs.py").exists()


def _env(seed=0):
    cfg = load_config([])
    try:
        return build_env(cfg, seed=seed)
    except MeshesMissingError:
        pytest.skip("collision meshes absents")


def _snap(state):
    cars = {a: (c.physics.position.copy(), c.physics.linear_velocity.copy(), c.ball_touches)
            for a, c in state.cars.items()}
    return state.ball.position.copy(), cars


def _drive_to_ball(env):
    return {a: np.tile(np.array([1, 0, 0, 0, 0, 0, 1, 0], dtype=np.float32), (8, 1)) for a in env.state.cars}


def test_mid_tick_engine_does_not_change_the_step():
    """Couper le step au tick 4 donne le même état final et les mêmes touches de balle qu'un step entier."""
    results = []
    for k in (None, 4):
        env = _env(3)
        env.reset()
        eng = env.transition_engine
        for i, rcar in enumerate(eng._cars.values()):            # départ fixe (kickoffs tirés sans graine)
            cs = rcar.get_state()
            cs.pos = rs.Vec(-1500.0 + 3000.0 * i, -2000.0, 17.0)
            cs.vel = cs.ang_vel = rs.Vec(0.0, 0.0, 0.0)
            cs.rot_mat = rs.RotMat(rs.Vec(0, 1, 0), rs.Vec(-1, 0, 0), rs.Vec(0, 0, 1))     # face à +y
            rcar.set_state(cs)
        ball = rs.BallState()                                     # balle devant la 1re voiture : elle la touche
        ball.pos = rs.Vec(-1500.0, -1700.0, 93.0)
        eng._arena.ball.set_state(ball)
        eng.snapshot_tick = k
        touches = 0
        for _ in range(40):
            state = env.transition_engine.step(_drive_to_ball(env), {})
            touches += sum(c.ball_touches for c in state.cars.values())
        results.append((*_snap(state), touches))
    (b0, c0, t0), (b1, c1, t1) = results
    np.testing.assert_allclose(b0, b1)
    assert t0 == t1 and t0 > 0                       # la voiture a touché la balle, compté pareil
    for a in c0:
        np.testing.assert_allclose(c0[a][0], c1[a][0])


def test_mid_tick_engine_keeps_touches_and_snapshot_tick():
    env = _env(5)
    env.reset()
    eng = env.transition_engine
    eng.snapshot_tick = 4
    t0 = eng._tick_count
    eng._touches = {k: 2 for k in eng._touches}
    actions = {a: np.zeros((8, 8), dtype=np.float32) for a in env.state.cars}
    state = eng.step(actions, {})
    assert eng.snapshot.tick_count == t0 + 4 and state.tick_count == t0 + 8
    assert all(c.ball_touches >= 2 for c in state.cars.values())   # touches d'avant le tick 4 gardées


def test_pad_order_matches_clone_locations():
    from rlagent.opponents.necto import pad_locations_of
    env = _env()
    if not HAS_RIPPLE:
        pytest.skip("clone Ripple absent")
    from rlagent.opponents.ripple import clone_modules
    obs_mod, _ = clone_modules()
    order = pad_order(pad_locations_of(env), obs_mod.BOOST_LOCATIONS)
    assert sorted(order.tolist()) == list(range(34))
    pads = pad_locations_of(env)[order]
    assert np.abs(pads[:, :2] - obs_mod.BOOST_LOCATIONS[:, :2]).max() <= 2.0


def test_bandit_locks_on_a_perfect_mode():
    b = ModeBandit(np.random.default_rng(0))
    assert {b.select() for _ in range(200)} == set(MODES)      # session fraîche : les 4 modes sont tirés
    b.record("stochastic", 1)
    assert all(b.select() == "stochastic" for _ in range(50))  # gagné sans défaite : gardé (règle de bandit.py)
    b.record("stochastic", -1)
    assert len({b.select() for _ in range(300)}) > 1


def test_specs():
    assert is_ripple_spec("ripple") and is_ripple_spec("ripple:det") and is_ripple_spec("ripple@v1.0:0.5")
    assert not is_ripple_spec("rain") and not is_ripple_spec("nexto")


@pytest.mark.skipif(not HAS_RIPPLE, reason="clone Ripple absent")
def test_ripple_decides_every_4_ticks_and_peeks_its_next_command():
    """Les commandes des ticks 4-7 (lues dans la file au tick 0) sont bien celles que rend la décision du tick 4."""
    from rlagent.opponents.necto import pad_locations_of
    from rlagent.opponents.nexto import bot_from_spec
    env = _env(1)
    bot = bot_from_spec("ripple:det", seed=0)
    bot.new_game(pad_locations_of(env))
    bot.trace = []
    env.reset()
    bot.on_reset(env.state)
    eng = env.transition_engine
    eng.snapshot_tick = bot.mid_tick
    blue = [a for a, c in env.state.cars.items() if c.team_num == 0]
    rows_seen = []
    for _ in range(30):
        bot.mid_state = eng.snapshot
        acts = bot.act(blue, env.state)
        rows_seen.append(acts[blue[0]].copy())
        for a, c in env.state.cars.items():
            if a not in blue:
                acts[a] = np.zeros((8, 8), dtype=np.float32)
        eng.step(acts, {})
        if env.state.goal_scored:
            break
    ticks = [t["tick"] for t in bot.trace]
    assert np.all(np.diff(ticks) == 4)
    applied = [t["applied"][0] for t in bot.trace]
    for i, rows in enumerate(rows_seen[:-1]):
        np.testing.assert_allclose(rows[:4], np.repeat(applied[2 * i][None], 4, axis=0))
        np.testing.assert_allclose(rows[4:], np.repeat(applied[2 * i + 1][None], 4, axis=0))
    first = bot.trace[0]["state"]
    if np.all(first.ball.position[:2] == 0) and all(np.abs(c.physics.linear_velocity).max() < 10
                                                    for c in first.cars.values()):
        assert np.all(np.asarray(applied[:6]) == 0)  # kickoff : file à zéro, 6 décisions de « réaction »
    else:
        np.testing.assert_allclose(applied[0], bot.trace[0]["applied"][0])


@pytest.mark.skipif(not HAS_RIPPLE, reason="clone Ripple absent")
def test_clone_without_meshes_link_is_never_written(tmp_path, monkeypatch):
    """Kaggle (06/12) : clone en lecture seule, sans `collision_meshes/` → copie privée au processus, clone intact."""
    import os
    import shutil

    from rlagent.opponents import ripple
    clone = tmp_path / "Ripple" / "src"
    clone.mkdir(parents=True)
    for name in ("obs.py", "act.py"):
        shutil.copyfile(RIPPLE_DIR / "src" / name, clone / name)
    monkeypatch.setattr(ripple, "RIPPLE_DIR", tmp_path / "Ripple")
    work = ripple._clone_src()
    try:
        assert sorted(p.name for p in clone.iterdir()) == ["act.py", "obs.py"]
        assert work != clone and (work / "collision_meshes" / "soccar" / "mesh_0.cmf").is_file()
        assert (work / "obs.py").read_bytes() == (clone / "obs.py").read_bytes()
    finally:                      # le lien d'abord (jamais rmtree à travers : ce sont nos meshes)
        link = work / "collision_meshes"
        os.rmdir(link) if os.name == "nt" else link.unlink()
        shutil.rmtree(work)
    assert (ripple.REPO_ROOT / "collision_meshes" / "soccar").is_dir()
