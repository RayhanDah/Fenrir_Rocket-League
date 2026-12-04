"""Palier 34 (03/12/2026, décision PO) : sparring contre le Nexto corrigé (retard d'action du bot.py), en argmax, 15 %
des épisodes ; GalactusV2 et Kira retirés ; aucune récompense ne change."""
import pytest

from rlagent.algo.worker import sparring_settings
from rlagent.config import load_config
from rlagent.curriculum import SkillCurriculum
from rlagent.opponents.nexto import NextoOpponent

V47755 = "pool/actor_0047755246364.pt"


@pytest.fixture(scope="module")
def cfg():
    return load_config(["kaggle_tpu", "s10"])


def stage(cfg, name):
    return next(s for s in cfg["curriculum"]["stages"] if s["name"] == name)


def test_stage_34_closes_the_curriculum(cfg):
    names = [s["name"] for s in cfg["curriculum"]["stages"]]
    assert names[-2:] == ["sparring_fort", "nexto_fidele"]
    assert stage(cfg, "sparring_fort")["advance"] == {"goals_per_min": 0}
    assert "advance" not in stage(cfg, "nexto_fidele")


def test_no_reward_change_same_lr(cfg):
    c = SkillCurriculum.from_cfg(cfg)
    i, j = c.names.index("sparring_fort"), c.names.index("nexto_fidele")
    assert c.stage_weights[i] == c.stage_weights[j]
    assert "rewards" not in stage(cfg, "nexto_fidele")
    c.index = i
    before = c.ppo_overrides()
    c.index = j
    assert c.ppo_overrides() == before


def test_resume_in_sparring_fort_moves_to_nexto_fidele(cfg):
    """Checkpoint de 47,80 G : sparring_fort depuis ~45,08 G → nexto_fidele après `patience` itérations."""
    c = SkillCurriculum.from_cfg(cfg)
    c.load_state_dict({"index": c.names.index("sparring_fort"), "stage_start": 45_080_000_000})
    step, m = 47_796_972_470, {"goals_per_min": 1.0}
    msgs = []
    for _ in range(c.patience):
        step += 400_000
        msgs.append(c.update(m, step))
    assert c.name == "nexto_fidele" and any(x and "nexto_fidele" in x for x in msgs)
    assert c.update(m, step + 10**10) is None                  # dernier palier : on y reste


def test_sparring_corrected_nexto_only(cfg):
    sp = sparring_settings(cfg)
    assert set(sp) == {"nexto"}
    assert sp["nexto"] == {"prob": pytest.approx(0.15), "beta": 1.0}
    assert NextoOpponent.ACTION_LAG == 6


def test_no_rollback_and_v47755_anchor(cfg):
    assert cfg["train"].get("rollback_to") is None
    assert V47755 in cfg["selfplay"]["anchors"]
