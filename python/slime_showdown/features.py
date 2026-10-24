"""Battle state as a fixed-length vector for the policy (gen 9 random battles, singles)."""

from __future__ import annotations

import numpy as np
from poke_env.battle import Battle, Pokemon

N_FEATURES = 4 * 5 + 6 * 5 + 5


def _mult(target: Pokemon | None, attacker_type) -> float:
    if target is None or attacker_type is None:
        return 1.0
    try:
        return float(target.damage_multiplier(attacker_type))
    except Exception:
        return 1.0


def features(battle: Battle) -> np.ndarray:
    me = battle.active_pokemon
    opp = battle.opponent_active_pokemon
    f: list[float] = []

    # The four known moves, in the order poke-env's actions 6-9 use.
    known = list(me.moves.values())[:4] if me is not None else []
    available = {m.id for m in battle.available_moves}
    for i in range(4):
        if i < len(known):
            m = known[i]
            acc = m.accuracy if isinstance(m.accuracy, (int, float)) and m.accuracy is not True else 1.0
            f += [
                1.0 if m.id in available else 0.0,
                m.base_power / 100.0,
                _mult(opp, m.type) / 4.0,
                1.0 if me is not None and m.type in me.types else 0.0,
                float(acc),
            ]
        else:
            f += [0.0, 0.0, 0.0, 0.0, 0.0]

    # The six team slots, in the order poke-env's switch actions 0-5 use.
    team = list(battle.team.values())
    for i in range(6):
        if i < len(team):
            p = team[i]
            offence = max((_mult(opp, t) for t in p.types if t is not None), default=1.0)
            defence = max((_mult(p, t) for t in (opp.types if opp else ()) if t is not None), default=1.0)
            f += [p.current_hp_fraction, 1.0 if p.fainted else 0.0, 1.0 if p.active else 0.0, offence / 4.0, defence / 4.0]
        else:
            f += [0.0, 1.0, 0.0, 0.0, 0.0]

    f += [
        me.current_hp_fraction if me is not None else 0.0,
        opp.current_hp_fraction if opp is not None else 0.0,
        sum(p.fainted for p in battle.team.values()) / 6.0,
        sum(p.fainted for p in battle.opponent_team.values()) / 6.0,
        min(battle.turn, 50) / 50.0,
    ]
    out = np.asarray(f, dtype=np.float32)
    assert out.shape == (N_FEATURES,), out.shape
    return out
