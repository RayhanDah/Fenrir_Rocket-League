"""Match miroir tracé (même bot des deux côtés) : latence décision → entrée appliquée, par couleur, et kickoffs miroir.

    python scripts/mirror_trace_analyze.py runs/s10_ppo_kaggle/real_2026-11-28/trace_bleu.jsonl \\
        runs/s10_ppo_kaggle/real_2026-11-28/trace_orange.jsonl

1. Latence : pour chaque décision du bot (ligne {"step", "a"}) qui change l'action, premier tick où le paquet RLBot
   montre ces commandes pour sa voiture (last_input). Écart en ticks, distribution par couleur.
2. Kickoffs : la voiture bleue et la voiture orange tournée de 180° doivent suivre la même trajectoire si rien ne
   distingue les côtés. Premier tick d'écart (position > 5 uu), écart à +0,5 / +1 s, première touche.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from rlgym.rocket_league.action_parsers import LookupTableAction

TABLE = LookupTableAction.make_lookup_table()
KICKOFF, COUNTDOWN = 2, 1


def load(path: Path):
    packets, steps = {}, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "step" in r:
                steps.append((r["step"], r["a"]))
            elif "p" in r:
                packets[r["f"]] = r
    return packets, steps


def same_controls(inp, ctrl) -> bool:
    return all(abs(float(a) - float(b)) < 0.02 for a, b in zip(inp, ctrl))


def latencies(packets, steps, team):
    frames = sorted(packets)
    out = Counter()
    prev = None
    for frame, a in steps:
        if a == prev:
            continue
        prev = a
        ctrl = TABLE[a]
        for f in range(frame, frame + 40):
            r = packets.get(f)
            if r is None:
                continue
            car = next((p for p in r["p"] if p["team"] == team), None)
            if car is not None and r["phase"] in (2, 3) and same_controls(car["in"], ctrl):
                out[f - frame] += 1
                break
        else:
            out["non trouvé"] += 1
    return out


def kickoffs(packets):
    frames = sorted(packets)
    res, prev_phase = [], None
    for f in frames:
        r = packets[f]
        if r["phase"] == KICKOFF and prev_phase == COUNTDOWN:
            res.append(f)
        prev_phase = r["phase"]
    return res


def mirror(v):
    return [-v[0], -v[1], v[2]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace_blue")
    ap.add_argument("trace_orange")
    args = ap.parse_args()
    pb, sb = load(Path(args.trace_blue))
    po, so = load(Path(args.trace_orange))
    packets = pb or po
    hb = {p["team"]: p.get("hb") for r in list(packets.values())[:1] for p in r["p"]}
    print(f"paquets {len(packets)} ; décisions bleu {len(sb)}, orange {len(so)} ; hitbox (premier paquet) {hb}")
    for name, steps, team in (("bleu", sb, 0), ("orange", so, 1)):
        lat = latencies(packets, steps, team)
        tot = sum(lat.values())
        num = {k: v for k, v in lat.items() if isinstance(k, int)}
        mean = sum(k * v for k, v in num.items()) / max(1, sum(num.values()))
        print(f"latence {name} : moyenne {mean:.2f} ticks sur {tot} changements ; "
              + ", ".join(f"{k}: {v}" for k, v in sorted(lat.items(), key=lambda kv: str(kv[0]).zfill(4))))
    print("\nkickoffs (go = tick du top départ) :")
    touch_first = Counter()
    for go in kickoffs(packets):
        first_gap, gaps, first_touch, inp_gap = None, {}, None, None
        for dt in range(0, 360):
            r = packets.get(go + dt)
            if r is None:
                continue
            cars = {p["team"]: p for p in r["p"]}
            if 0 not in cars or 1 not in cars:
                continue
            d = math.dist(cars[0]["pos"], mirror(cars[1]["pos"]))
            if first_gap is None and d > 5:
                first_gap = dt
            if inp_gap is None and not same_controls(cars[0]["in"], cars[1]["in"]):
                inp_gap = dt
            if dt in (30, 60, 120):
                gaps[dt] = round(d)
            b = r.get("b")
            if first_touch is None and b and math.hypot(*b[1]) > 30:
                bp = b[0]
                d0, d1 = math.dist(cars[0]["pos"], bp), math.dist(cars[1]["pos"], bp)
                first_touch = ("bleu" if d0 < d1 else "orange", dt)
        if first_touch:
            touch_first[first_touch[0]] += 1
        spawn = None
        r0 = packets.get(go)
        if r0:
            spawn = [tuple(round(x) for x in p["pos"][:2]) for p in r0["p"]]
        print(f"  go {go} spawn {spawn} : entrées différentes dès +{inp_gap}, trajectoires écartées (>5 uu) dès "
              f"+{first_gap}, écart {gaps}, 1re touche {first_touch}")
    print("première touche au kickoff :", dict(touch_first))


if __name__ == "__main__":
    main()
