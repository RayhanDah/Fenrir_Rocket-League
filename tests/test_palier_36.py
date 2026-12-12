"""Palier 36 (10/12/2026, décision PO) : sparring contre Rain sur 15 % des épisodes, départ à beta 0,9 puis pleine force ;
Ripple 8 %, Nexto corrigé 5 % ; aucune récompense ne change."""
import pytest

from rlagent.algo.worker import bot_action_code, bot_of_code, sparring_settings
from rlagent.config import load_config
from rlagent.curriculum import SkillCurriculum
from rlagent.train import sparring_promotion

V53610 = "pool/actor_0053610012124.pt"


@pytest.fixture(scope="module")
def cfg():
    return load_config(["kaggle_tpu", "s10"])


def stage(cfg, name):
    return next(s for s in cfg["curriculum"]["stages"] if s["name"] == name)


def test_stage_36_closes_the_curriculum(cfg):
    names = [s["name"] for s in cfg["curriculum"]["stages"]]
    assert names[-3:-1] == ["ripple", "rain"]
    assert stage(cfg, "rain")["advance"] == {"goals_per_min": 0}   # session 20 : passage à consolidation_bots


def test_no_reward_change_same_lr(cfg):
    c = SkillCurriculum.from_cfg(cfg)
    i, j = c.names.index("ripple"), c.names.index("rain")
    assert c.stage_weights[i] == c.stage_weights[j]
    assert "rewards" not in stage(cfg, "rain")
    c.index = i
    before = c.ppo_overrides()
    c.index = j
    assert c.ppo_overrides() == before


def test_resume_in_ripple_moves_to_rain(cfg):
    """Checkpoint de 53,72 G : ripple depuis ~51,26 G → rain après `patience` itérations."""
    c = SkillCurriculum.from_cfg(cfg)
    c.load_state_dict({"index": c.names.index("ripple"), "stage_start": 51_258_820_129})
    step, m = 53_715_280_002, {"goals_per_min": 1.0}
    msgs = []
    for _ in range(c.patience):
        step += 400_000
        msgs.append(c.update(m, step))
    assert c.name == "rain" and any(x and "rain" in x for x in msgs)
    assert c.update(m, step + 10**10) is None                  # dernier palier : on y reste


def test_sparring_rain_ripple_nexto(cfg):
    # Parts revues au palier 37 (test_palier_37) ; Rain reste un bot de sparring codable à beta 0,9.
    assert set(sparring_settings(cfg)) == {"nexto", "rain", "ripple"}
    assert bot_of_code(bot_action_code("rain", 0.9)) == ("rain", pytest.approx(0.9))


def test_rain_is_not_promoted_at_its_starting_level(cfg):
    """v53610 marque déjà 30 % des buts à beta 0,9 : le seuil doit être au-dessus, sinon pleine force dès le départ."""
    _, score, step = sparring_promotion(cfg["selfplay"], "rain")
    assert score == pytest.approx(0.35) and step == pytest.approx(0.1)


def test_no_rollback_and_v53610_anchor(cfg):
    assert cfg["train"].get("rollback_to") is None
    assert V53610 in cfg["selfplay"]["anchors"]
