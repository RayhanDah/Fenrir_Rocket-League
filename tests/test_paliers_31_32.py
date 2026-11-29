"""Paliers 31-32 (29/11/2026, décision PO, dernier run) : retour à v39795 puis consolidation, seul le lr baisse."""
import pytest

from rlagent.config import load_config
from rlagent.curriculum import SkillCurriculum

V39795 = "pool/actor_0039795094002.pt"
NEW = ["consolidation", "affinage"]


@pytest.fixture(scope="module")
def cfg():
    return load_config(["kaggle_tpu", "s10"])


def stage(cfg, name):
    return next(s for s in cfg["curriculum"]["stages"] if s["name"] == name)


def test_stages_31_32_close_the_curriculum(cfg):
    names = [s["name"] for s in cfg["curriculum"]["stages"]]
    assert names[-3:] == ["sortir_defenseur"] + NEW
    assert stage(cfg, "consolidation")["min_steps"] == 1_500_000_000
    assert stage(cfg, "consolidation")["advance"] == {"goals_per_min": 0}
    assert "advance" not in stage(cfg, "affinage")


def test_no_reward_changes(cfg):
    c = SkillCurriculum.from_cfg(cfg)
    w = [c.stage_weights[c.names.index(n)] for n in ["sortir_defenseur"] + NEW]
    assert w[0] == w[1] == w[2]
    assert all("rewards" not in stage(cfg, n) for n in NEW)


def test_learning_rate_steps_down_entropy_unchanged(cfg):
    c = SkillCurriculum.from_cfg(cfg)
    lr = lambda o: (o.get("lr_actor", cfg["ppo"]["lr_actor"]), o.get("lr_critic", cfg["ppo"]["lr_critic"]))  # noqa: E731
    seen = {}
    for n in ["sortir_defenseur"] + NEW:
        c.index = c.names.index(n)
        seen[n] = c.ppo_overrides()
    assert lr(seen["sortir_defenseur"]) == (1.0e-4, 1.0e-4)          # hérité du palier 3 « avance »
    assert lr(seen["consolidation"]) == (5.0e-5, 1.0e-4)
    assert lr(seen["affinage"]) == (2.5e-5, 5.0e-5)
    assert seen["sortir_defenseur"]["ent_coef"] == seen["consolidation"]["ent_coef"] == seen["affinage"]["ent_coef"]


def test_resume_in_stage_30_reaches_affinage(cfg):
    """Reprise du checkpoint de 41,40 G (palier 30, 3,62 G steps dedans) : consolidation après `patience` itérations,
    affinage 1,5 G plus tard."""
    c = SkillCurriculum.from_cfg(cfg)
    c.load_state_dict({"index": c.names.index("sortir_defenseur"), "stage_start": 37_789_000_000})
    step, m = 41_402_827_109, {"goals_per_min": 1.0}
    for _ in range(c.patience - 1):
        step += 400_000
        assert c.update(m, step) is None
    step += 400_000
    assert "consolidation" in c.update(m, step)
    start = step
    while step - start < 1_500_000_000:
        step += 400_000
        assert c.update(m, step) is None
    msgs = []
    for _ in range(c.patience):
        step += 400_000
        msgs.append(c.update(m, step))
    assert c.name == "affinage" and any(x and "affinage" in x for x in msgs)
    assert c.update(m, step + 10**10) is None                  # dernier palier : on y reste


def test_session_15_rolls_back_to_v39795_and_measures_against_it(cfg):
    assert cfg["train"]["rollback_to"] == V39795
    assert V39795 in cfg["selfplay"]["anchors"]
    assert cfg["selfplay"]["sparring"]["bots"]["nexto"]["prob"] == 0.09          # sparring inchangé
