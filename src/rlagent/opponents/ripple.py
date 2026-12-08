"""Ripple (Rolv, bot RLBot v5 du botpack, MMR 1v1 ~1220 : entre Nexto et Rain) comme adversaire dans nos audits et
en sparring.

Le clone `dist/opponents/Ripple` (ignoré par git, licence CC BY-NC-SA 4.0 : usage non commercial, rien n'en est
copié ici) fournit les modèles ONNX et le code de l'observation (`src/obs.py`) et de la file d'actions
(`src/act.py`), importés tels quels à l'exécution. Ce module ne refait que :
  - la vue `V1GameState` de rlgym_compat à partir de notre `GameState` RLGym 2 (`_V1State`) ;
  - la boucle de décision de `src/bot.py` (une décision tous les 4 ticks, `prev_prev_actions`, kickoffs
    échantillonnés tant que la balle est au centre) ;
  - le choix du mode d'action par épisode (`src/bandit.py` : échantillonnage de Thompson entre KL, KL inverse,
    échantillonné et argmax, mémoire d'une session = d'une partie).

Rythme : Ripple décide tous les 4 ticks mais applique l'action choisie 6 décisions (24 ticks) plus tôt (file de 6,
son « temps de réaction » appris). Les 8 commandes d'un de nos steps sont donc connues dès le début du step ; la
décision du tick 4 est calculée au step suivant, sur l'état du tick 4 gardé par le moteur (`env/factory.py`,
`mid_tick_engine`, `snapshot_tick = 4`). La cadence du vrai bot est ainsi reproduite exactement.

Spec : `ripple` (comme le vrai bot : bandit), `ripple:det|stoch|kl|ikl` (un mode fixe), `ripple:<beta>` avec beta < 1
(échantillonné, logits × log((1+b)/(1−b))/log 3 : 0,5 = mode `stoch` du bot, plus bas = plus faible ; beta 1 =
bandit). `ripple@v1.0:...` pour la version 1.0.
Écarts connus avec le vrai jeu : `on_ground` vient des roues de RocketSim (pas de l'`air_state` du paquet) ;
décision prise au tick 0 du kickoff (le vrai bot : 1er paquet de la phase Kickoff) ; physique RocketSim ; en
entraînement, la mémoire du bandit est remise à zéro toutes les `MATCH_EPISODES` remises en jeu (≈ une partie).
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
from rlgym.rocket_league.api import GameState

from .necto import NectoOpponent

REPO_ROOT = Path(__file__).resolve().parents[3]
RIPPLE_DIR = Path(os.environ.get("RLAGENT_RIPPLE_DIR") or REPO_ROOT / "dist" / "opponents" / "Ripple")
TICK_SKIP = 8            # notre pas
DECISION_TICKS = 4       # pas de Ripple
MATCH_EPISODES = 10      # entraînement : remises en jeu par « partie » (mémoire du bandit)
MODES = ("kl", "inverse-kl", "stochastic", "deterministic")      # ordre de BANDIT_MODES (bandit.py)
MODE_ALIASES = {"det": "deterministic", "stoch": "stochastic", "kl": "kl", "ikl": "inverse-kl"}
INPUT_NAMES = ("main", "others", "ball", "actions", "boosts")
DOUBLEJUMP_MAX_DELAY = 1.25


def is_ripple_spec(spec: str) -> bool:
    return spec == "ripple" or spec.startswith("ripple:") or spec.startswith("ripple@")


def _clone_src() -> Path:
    """Dossier d'où charger obs.py / act.py. obs.py exige `collision_meshes/` à côté de lui : lien vers NOTRE dump
    (jamais de meshes tiers). Si le clone l'a déjà (poste du PO : jonction faite à la main), on le prend tel quel.
    Sinon (Kaggle : dataset en lecture seule, 200+ workers en parallèle), copie des deux fichiers dans un dossier
    temporaire propre au processus, avec le lien dedans ; rien n'est écrit dans le clone."""
    src = RIPPLE_DIR / "src"
    if (src / "collision_meshes" / "soccar" / "mesh_0.cmf").is_file():
        return src
    import shutil
    import tempfile
    from ..env.factory import REPO_ROOT as ROOT
    ours = Path(os.environ.get("RS_COLLISION_MESHES") or ROOT / "collision_meshes").resolve()
    if not (ours / "soccar").is_dir():
        raise FileNotFoundError(f"collision meshes du PO absents : {ours}")
    work = Path(tempfile.mkdtemp(prefix=f"ripple_src_{os.getpid()}_"))
    for name in ("obs.py", "act.py"):
        shutil.copyfile(src / name, work / name)
    target = work / "collision_meshes"
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(ours), str(target))
    else:
        target.symlink_to(ours, target_is_directory=True)
    return work


_MODULES = None


def clone_modules():
    """(obs, act) du clone. rlgym_compat n'y sert qu'aux annotations et à ORANGE_TEAM : remplacé s'il manque."""
    global _MODULES
    if _MODULES is None:
        if not (RIPPLE_DIR / "src" / "obs.py").exists():
            raise FileNotFoundError(f"Ripple absent : {RIPPLE_DIR / 'src'} (cloner Rolv-Arild/Ripple-RLBot dans "
                                    "dist/opponents/Ripple)")
        src = _clone_src()
        try:
            import rlgym_compat  # noqa: F401
        except ImportError:
            stub = types.ModuleType("rlgym_compat")
            stub.ORANGE_TEAM, stub.BLUE_TEAM = 1, 0
            stub.V1PlayerData = stub.V1GameState = object
            sys.modules["rlgym_compat"] = stub
        mods = []
        for name in ("obs", "act"):                  # noms uniques : « obs » / « act » sont trop courants
            spec = importlib.util.spec_from_file_location(f"ripple_clone_{name}", src / f"{name}.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            mods.append(mod)
        _MODULES = tuple(mods)
    return _MODULES


def model_paths(version: str = "v1.1") -> tuple[Path, Path]:
    d = RIPPLE_DIR / "bots" / version
    return d / f"ripple-{version}.onnx", d / f"ripple-{version}-bcm.onnx"


class OnnxModel:
    def __init__(self, path: Path):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads = o.inter_op_num_threads = 1
        o.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        o.add_session_config_entry("session.intra_op.allow_spinning", "0")
        o.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
        if tuple(x.name for x in self.session.get_inputs()) != INPUT_NAMES:
            raise ValueError(f"entrées ONNX inattendues dans {path}")

    def __call__(self, observation) -> np.ndarray:
        feed = {n: np.ascontiguousarray(x, dtype=np.float32) for n, x in zip(INPUT_NAMES, observation)}
        return self.session.run(["logits"], feed)[0]


_SESSIONS: dict = {}


def load_models(version: str = "v1.1") -> tuple[OnnxModel, OnnxModel]:
    if version not in _SESSIONS:
        policy, base = model_paths(version)
        if not policy.exists():
            raise FileNotFoundError(f"modèle Ripple absent : {policy}")
        _SESSIONS[version] = (OnnxModel(policy), OnnxModel(base))
    return _SESSIONS[version]


def log_softmax(logits: np.ndarray) -> np.ndarray:
    s = logits.astype(np.float64) - np.max(logits, axis=-1, keepdims=True)
    return s - np.log(np.exp(s).sum(axis=-1, keepdims=True))


# --- vue V1GameState (rlgym_compat 2.3.6, v1/player_data.py + v1/physics_object.py) ---------------------------------
class _V1Phys:
    __slots__ = ("position", "linear_velocity", "angular_velocity", "_rot")

    def __init__(self, p):
        self.position = np.asarray(p.position, dtype=np.float64)
        self.linear_velocity = np.asarray(p.linear_velocity, dtype=np.float64)
        self.angular_velocity = np.asarray(p.angular_velocity, dtype=np.float64)
        self._rot = np.asarray(p.rotation_mtx, dtype=np.float64) if getattr(p, "rotation_mtx", None) is not None \
            else np.eye(3)

    def rotation_mtx(self):
        return self._rot

    def forward(self):
        return self._rot[:, 0]

    def up(self):
        return self._rot[:, 2]


class _V1Player:
    __slots__ = ("player_id", "team_num", "is_demoed", "on_ground", "has_jump", "has_flip", "boost_amount", "car_data")

    def __init__(self, agent, car):
        self.player_id = agent
        self.team_num = int(car.team_num)
        self.is_demoed = bool(car.is_demoed)
        self.on_ground = bool(car.on_ground)
        self.has_jump = not car.has_jumped
        self.has_flip = (not car.has_flipped and not car.has_double_jumped
                         and car.air_time_since_jump < DOUBLEJUMP_MAX_DELAY)
        self.boost_amount = float(car.boost_amount) / 100.0
        self.car_data = _V1Phys(car.physics)


class _V1State:
    """Ce que lisent obs.py / act.py : players (contrôlés d'abord, comme bot.py), ball, boost_pads (ordre BOOST_LOCATIONS
    du clone = ordre RLBot)."""

    def __init__(self, state: GameState, controlled: list, pad_order: np.ndarray):
        others = [a for a in state.cars if a not in controlled]
        self.players = [_V1Player(a, state.cars[a]) for a in list(controlled) + others]
        self.ball = _V1Phys(state.ball)
        self.boost_pads = (np.asarray(state.boost_pad_timers)[pad_order] == 0).astype(np.float32)


def pad_order(pad_locations: np.ndarray, boost_locations: np.ndarray) -> np.ndarray:
    """Indice, dans l'ordre de nos timers, de chaque pad du clone (à 5 uu près : le clone a un 3310 pour 3308)."""
    pads = np.asarray(pad_locations, dtype=np.float64)
    idx = []
    for loc in np.asarray(boost_locations, dtype=np.float64):
        d = np.abs(pads[:, :2] - loc[:2]).max(axis=1)
        j = int(np.argmin(d))
        if d[j] > 5:
            raise ValueError(f"pad du clone sans équivalent : {loc}")
        idx.append(j)
    if len(set(idx)) != len(idx):
        raise ValueError("appariement des pads non bijectif")
    return np.array(idx)


# --- bandit (bandit.py, une session sans fichier : mémoire d'une partie) --------------------------------------------
class ModeBandit:
    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.wins = np.zeros(len(MODES))
        self.losses = np.zeros(len(MODES))

    def select(self) -> str:
        # Contexte exact seul (session fraîche, un seul adversaire) : alpha = wins + 0,5, beta = losses + 0,5.
        perfect = (self.wins > 0) & (self.losses == 0)
        if perfect.any():
            return MODES[int(np.argmax(perfect))]
        return MODES[int(np.argmax(self.rng.beta(self.wins + 0.5, self.losses + 0.5)))]

    def record(self, mode: str, outcome: int) -> None:
        i = MODES.index(mode)
        self.wins[i] += outcome > 0
        self.losses[i] += outcome < 0


class RippleOpponent(NectoOpponent):
    """Pilote les voitures Ripple d'une équipe (hivemind) ; interface de `NectoOpponent`. `act()` à chaque step rend
    8 lignes de commandes ; `mid_state` (état du tick 4 du step précédent) doit être donné avant (`mid_tick`)."""

    name = "ripple"
    mid_tick = DECISION_TICKS

    def __init__(self, beta: float = 1.0, mode: str | None = None, version: str = "v1.1", seed: int | None = None,
                 stochastic_kickoffs: bool = True):
        self.beta = float(beta)
        self.fixed_mode = mode
        self.version = version
        self.stochastic_kickoffs = stochastic_kickoffs
        self.rng = np.random.default_rng(seed)
        self.model, self.base = load_models(version)
        self.obs_mod, self.act_mod = clone_modules()
        self.mid_state = None
        self.trace = None             # liste : chaque décision y est notée (scripts/ripple_check.py)
        self.pads = None
        self.bandit = ModeBandit(self.rng)
        self.episodes = 0
        self._clear_episode()

    @classmethod
    def from_spec(cls, spec: str, seed: int | None = None) -> RippleOpponent:
        head, _, arg = spec.partition(":")
        version = head.split("@", 1)[1] if "@" in head else "v1.1"
        if arg in MODE_ALIASES:
            return cls(mode=MODE_ALIASES[arg], version=version, seed=seed)
        return cls(beta=float(arg) if arg else 1.0, version=version, seed=seed)

    def _clear_episode(self) -> None:
        self.controlled = None
        self.queue = None
        self.pending = None           # tick de la décision à rattraper (tick 4 du step précédent)
        self.last_tick = None
        self.mode = None
        self.active = False

    def new_game(self, pad_locations: np.ndarray) -> None:
        self.pads = pad_order(pad_locations, self.obs_mod.BOOST_LOCATIONS)
        self.bandit = ModeBandit(self.rng)
        self.episodes = 0
        self._clear_episode()

    def on_reset(self, state: GameState) -> None:
        self.episodes += 1
        if self.episodes > MATCH_EPISODES and self.fixed_mode is None:   # nouvelle « partie » en entraînement
            self.bandit = ModeBandit(self.rng)
            self.episodes = 1
        self._clear_episode()

    def on_episode_end(self, state: GameState) -> None:
        """Résultat de l'épisode pour le bandit (+1 but de Ripple, −1 encaissé, 0 sans but)."""
        if not self.active or self.mode is None or self.fixed_mode is not None:
            return
        outcome = 0
        if state.goal_scored:
            team = state.cars[self.controlled[0]].team_num
            outcome = 1 if state.scoring_team == team else -1
        self.bandit.record(self.mode, outcome)
        self.active = False

    def step_beta(self, state: GameState) -> float:
        return self.beta

    def _start(self, agents: list, state: GameState) -> None:
        """bot.py reset() : file de 6 décisions, obs et parseur neufs ; kickoff → file à zéro, sinon NaN."""
        self.controlled = sorted(agents)
        self.queue = np.zeros((6, len(self.controlled), 8))
        self.obs = self.obs_mod.RippleObs(self.queue)
        self.parser = self.act_mod.RippleAction(self.queue)
        self.obs.reset(_V1State(state, self.controlled, self.pads))
        self.actions = np.nan_to_num(self.queue[-1], nan=0.0).copy()
        self.fresh = True
        if self.fixed_mode is not None:
            self.mode = self.fixed_mode
        elif self.beta < 1.0:
            self.mode = "stochastic"
        else:
            self.mode = self.bandit.select()
        self.active = True

    def _select(self, observation, stochastic: bool) -> np.ndarray:
        logits = self.model(observation)
        mode = "stochastic" if stochastic else self.mode
        if mode == "deterministic":
            return logits.argmax(-1)
        if mode == "stochastic":
            scale = 1.0
            if not stochastic and self.beta < 1.0 and self.fixed_mode is None:
                scale = 0.0 if self.beta <= 0 else float(np.log((self.beta + 1) / (1 - self.beta)) / np.log(3))
            logp = log_softmax(logits * scale)
            cdf = np.cumsum(np.exp(logp), axis=-1)
            return np.minimum((self.rng.random((len(logits), 1)) >= cdf).sum(axis=-1), logits.shape[-1] - 1)
        logp, logb = log_softmax(logits), log_softmax(self.base(observation))
        weight = logp if mode == "kl" else logb
        return (np.exp(weight) * (logp - logb)).argmax(-1)

    def _decide(self, state: GameState, tick: int) -> np.ndarray:
        """Une décision de bot.py get_outputs : rend les commandes appliquées pendant les 4 ticks suivants."""
        v1 = _V1State(state, self.controlled, self.pads)
        self.obs.pre_step(v1, len(self.controlled), elapsed_ticks=DECISION_TICKS)
        self.obs.prev_prev_actions[:len(self.controlled)] = self.actions
        stochastic = self.stochastic_kickoffs and bool(np.all(np.asarray(state.ball.position[:2]) == 0))
        chosen = self._select(self.obs.current_obs, stochastic)
        self.actions = self.parser.parse_actions(chosen, v1)
        if self.trace is not None:
            self.trace.append({"tick": tick, "state": state, "obs": tuple(x.copy() for x in self.obs.current_obs),
                               "chosen": np.asarray(chosen).copy(), "applied": self.actions.copy(),
                               "controlled": list(self.controlled), "mode": self.mode, "kickoff_sample": stochastic,
                               "start": self.fresh})
        self.fresh = False
        return self.actions

    def act(self, agents: list, state: GameState) -> dict:
        tick = int(state.tick_count)
        if self.controlled is None or sorted(agents) != self.controlled:
            self._start(agents, state)
        elif self.pending is not None:
            mid = self.mid_state
            if mid is not None and int(mid.tick_count) == self.pending and tick == self.pending + DECISION_TICKS:
                self._decide(mid, self.pending)
            else:                     # step manqué (ne devrait pas arriver dans un épisode) : on repart à zéro
                self._start(agents, state)
        first = self._decide(state, tick).copy()
        second = np.nan_to_num(self.queue[-1, :len(self.controlled)], nan=0.0)   # rendu par la décision du tick +4
        self.pending, self.last_tick = tick + DECISION_TICKS, tick
        out = {}
        for row, agent in enumerate(self.controlled):
            out[agent] = np.vstack([np.repeat(first[row][None], DECISION_TICKS, axis=0),
                                    np.repeat(second[row][None], TICK_SKIP - DECISION_TICKS, axis=0)]
                                   ).astype(np.float32)
        return {a: out[a] for a in agents}


CHECK_SUMMARY = REPO_ROOT / "dist" / "opponents" / "ripple_check.json"
KNOWN_GAPS = ("écarts non mesurables sans le jeu : physique RocketSim, on_ground des roues (pas l'air_state), "
              "1re décision au tick 0 du kickoff")


def fidelity_report(spec: str = "ripple") -> dict:
    if not CHECK_SUMMARY.exists():
        return {"texte": "adaptateur NON vérifié : lancer scripts/ripple_check.py dump puis compare\n" + KNOWN_GAPS}
    r = json.loads(CHECK_SUMMARY.read_text(encoding="utf-8"))
    txt = (f"vs code du clone sur {r['decisions']} décisions : obs identique {r['obs_identique_%']:.1f} % "
           f"(écart max {r['obs_max']:.3g}), action identique {r['actions_identiques_%']:.1f} %\n" + KNOWN_GAPS)
    return {**r, "texte": txt}
