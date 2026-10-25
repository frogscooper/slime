"""The evolved slime's senses: a fixed rule that turns the battle into food at the 10 sites.

No learning happens here. Six sensitivities (evolved along with the slime's body) only scale
how much each signal counts:
  move sites    damage * expected damage + status * (1 if the move does no direct damage)
  switch sites  bias + matchup * type matchup + health * that member's HP
                + rescue * (1 - the active Pokémon's HP)
Food is clipped to [0, 1]; illegal options get none (the slime brain enforces that too).
"""

from __future__ import annotations

import numpy as np

from .features import _mult

SENSITIVITIES = ["damage", "status", "switch_bias", "matchup", "health", "rescue"]


def food(battle, w: dict[str, float]) -> np.ndarray:
    out = np.zeros(10)
    if battle is None:
        return out
    me = battle.active_pokemon
    opp = battle.opponent_active_pokemon
    known = list(me.moves.values())[:4] if me is not None else []
    for i, m in enumerate(known):
        acc = m.accuracy if isinstance(m.accuracy, (int, float)) and m.accuracy is not True else 1.0
        if m.base_power > 0:
            stab = 1.5 if me is not None and m.type in me.types else 1.0
            dmg = m.base_power / 100.0 * _mult(opp, m.type) * stab * float(acc)
            out[6 + i] = w["damage"] * dmg
        else:
            out[6 + i] = w["status"]
    me_hp = me.current_hp_fraction if me is not None else 1.0
    for i, p in enumerate(list(battle.team.values())[:6]):
        if p.fainted or p.active:
            continue
        offence = max((_mult(opp, t) for t in p.types if t is not None), default=1.0)
        defence = max((_mult(p, t) for t in (opp.types if opp else ()) if t is not None), default=1.0)
        matchup = (offence - defence) / 4.0
        out[i] = w["switch_bias"] + w["matchup"] * matchup + w["health"] * p.current_hp_fraction + w["rescue"] * (1.0 - me_hp)
    return np.clip(out, 0.0, 1.0)
