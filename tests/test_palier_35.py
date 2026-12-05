"""Palier 35 (06/12/2026, décision PO) : sparring contre Ripple (bandit de modes, beta 1) sur 15 % des épisodes, Nexto
corrigé 10 % ; aucune récompense ne change."""
import pytest

from rlagent.algo.worker import bot_action_code, bot_of_code, sparring_settings
from rlagent.config import load_config
from rlagent.curriculum import SkillCurriculum

V51250 = "pool/actor_0051250304969.pt"


@pytest.fixture(scope="module")
def cfg():
    return load_config(["kaggle_tpu", "s10"])


def stage(cfg, name):
    return next(s for s in cfg["curriculum"]["stages"] if s["name"] == name)


def test_stage_35_closes_the_curriculum(cfg):
    names = [s["name"] for s in cfg["curriculum"]["stages"]]
    assert names[-2:] == ["nexto_fidele", "ripple"]
    assert "advance" not in stage(cfg, "ripple")


def test_no_reward_change_same_lr(cfg):
    c = SkillCurriculum.from_cfg(cfg)
    i, j = c.names.index("nexto_fidele"), c.names.index("ripple")
    assert c.stage_weights[i] == c.stage_weights[j]
    assert "rewards" not in stage(cfg, "ripple")
    c.index = i
    before = c.ppo_overrides()
    c.index = j
    assert c.ppo_overrides() == before


def test_resume_in_nexto_fidele_moves_to_ripple(cfg):
    """Checkpoint de 51,25 G : nexto_fidele depuis ~47,80 G → ripple après `patience` itérations."""
    c = SkillCurriculum.from_cfg(cfg)
    c.load_state_dict({"index": c.names.index("nexto_fidele"), "stage_start": 47_805_000_000})
    step, m = 51_250_304_969, {"goals_per_min": 1.0}
    msgs = []
    for _ in range(c.patience):
        step += 400_000
        msgs.append(c.update(m, step))
    assert c.name == "ripple" and any(x and "ripple" in x for x in msgs)
    assert c.update(m, step + 10**10) is None                  # dernier palier : on y reste


def test_sparring_ripple_and_nexto(cfg):
    sp = sparring_settings(cfg)
    assert sp == {"nexto": {"prob": pytest.approx(0.10), "beta": 1.0},
                  "ripple": {"prob": pytest.approx(0.15), "beta": 1.0}}
    assert bot_of_code(bot_action_code("ripple", 1.0)) == ("ripple", 1.0)


def test_no_rollback_and_v51250_anchor(cfg):
    assert cfg["train"].get("rollback_to") is None
    assert V51250 in cfg["selfplay"]["anchors"]
