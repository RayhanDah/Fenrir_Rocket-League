"""Palier 37 (12/12/2026, décision PO) : consolidation contre les trois bots à parts presque égales (Rain 10 %,
Ripple 9 %, Nexto corrigé 9 %), en argmax ; aucune récompense ne change."""
import pytest

from rlagent.algo.worker import sparring_settings
from rlagent.config import load_config
from rlagent.curriculum import SkillCurriculum

V55975 = "pool/actor_0055975248099.pt"


@pytest.fixture(scope="module")
def cfg():
    return load_config(["kaggle_tpu", "s10"])


def stage(cfg, name):
    return next(s for s in cfg["curriculum"]["stages"] if s["name"] == name)


def test_stage_37_closes_the_curriculum(cfg):
    names = [s["name"] for s in cfg["curriculum"]["stages"]]
    assert names[-2:] == ["rain", "consolidation_bots"]
    assert stage(cfg, "rain")["advance"] == {"goals_per_min": 0}
    assert "advance" not in stage(cfg, "consolidation_bots")


def test_no_reward_change_same_lr(cfg):
    c = SkillCurriculum.from_cfg(cfg)
    i, j = c.names.index("rain"), c.names.index("consolidation_bots")
    assert c.stage_weights[i] == c.stage_weights[j]
    assert "rewards" not in stage(cfg, "consolidation_bots")
    c.index = i
    before = c.ppo_overrides()
    c.index = j
    assert c.ppo_overrides() == before


def test_resume_in_rain_moves_to_consolidation(cfg):
    """Checkpoint de 55,98 G : rain depuis ~53,72 G → consolidation_bots après `patience` itérations."""
    c = SkillCurriculum.from_cfg(cfg)
    c.load_state_dict({"index": c.names.index("rain"), "stage_start": 53_723_653_960})
    step, m = 55_975_779_446, {"goals_per_min": 1.0}
    msgs = []
    for _ in range(c.patience):
        step += 400_000
        msgs.append(c.update(m, step))
    assert c.name == "consolidation_bots" and any(x and "consolidation_bots" in x for x in msgs)
    assert c.update(m, step + 10**10) is None


def test_three_bots_near_equal_argmax(cfg):
    s = sparring_settings(cfg)
    assert s == {"nexto": {"prob": pytest.approx(0.09), "beta": 1.0},
                 "rain": {"prob": pytest.approx(0.10), "beta": 1.0},
                 "ripple": {"prob": pytest.approx(0.09), "beta": 1.0}}
    assert sum(b["prob"] for b in s.values()) == pytest.approx(0.28)


def test_no_rollback_and_v55975_anchor(cfg):
    assert cfg["train"].get("rollback_to") is None
    assert V55975 in cfg["selfplay"]["anchors"]
