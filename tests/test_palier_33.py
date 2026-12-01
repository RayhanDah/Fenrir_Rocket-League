"""Palier 33 (01/12/2026, décision PO, option A) : reprise de la fin de la session 15 sans retour, GalactusV2 et Kira
remis en sparring, aucune récompense ne change."""
import pytest

from rlagent.algo.worker import sparring_settings
from rlagent.config import load_config
from rlagent.curriculum import SkillCurriculum

V45065 = "pool/actor_0045065233530.pt"


@pytest.fixture(scope="module")
def cfg():
    return load_config(["kaggle_tpu", "s10"])


def stage(cfg, name):
    return next(s for s in cfg["curriculum"]["stages"] if s["name"] == name)


def test_stage_33_closes_the_curriculum(cfg):
    names = [s["name"] for s in cfg["curriculum"]["stages"]]
    assert names[-3:] == ["consolidation", "affinage", "sparring_fort"]
    assert stage(cfg, "affinage")["advance"] == {"goals_per_min": 0}
    assert "advance" not in stage(cfg, "sparring_fort")


def test_no_reward_change_same_lr(cfg):
    c = SkillCurriculum.from_cfg(cfg)
    i, j = c.names.index("affinage"), c.names.index("sparring_fort")
    assert c.stage_weights[i] == c.stage_weights[j]
    assert "rewards" not in stage(cfg, "sparring_fort")
    c.index = i
    before = c.ppo_overrides()
    c.index = j
    assert c.ppo_overrides() == before


def test_resume_in_affinage_moves_to_sparring_fort(cfg):
    """Checkpoint de 45,08 G : affinage depuis ~42,95 G → sparring_fort après `patience` itérations."""
    c = SkillCurriculum.from_cfg(cfg)
    c.load_state_dict({"index": c.names.index("affinage"), "stage_start": 42_950_000_000})
    step, m = 45_079_356_829, {"goals_per_min": 1.0}
    msgs = []
    for _ in range(c.patience):
        step += 400_000
        msgs.append(c.update(m, step))
    assert c.name == "sparring_fort" and any(x and "sparring_fort" in x for x in msgs)
    assert c.update(m, step + 10**10) is None                  # dernier palier : on y reste


def test_no_rollback_and_v45065_anchor(cfg):
    assert cfg["train"].get("rollback_to") is None
    assert V45065 in cfg["selfplay"]["anchors"]


def test_sparring_galactus_kira_back(cfg):
    sp = sparring_settings(cfg)
    assert set(sp) == {"galactus", "kira", "nexto"}
    assert sum(b["prob"] for b in sp.values()) == pytest.approx(0.14)
    assert sp["nexto"]["prob"] == pytest.approx(0.06)
    assert all(0.0 < b["beta"] <= 1.0 for b in sp.values())
