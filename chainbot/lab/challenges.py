"""Challenge mode definitions and canonical modifier builders for Puyo Lab and Tetris Lab."""
from __future__ import annotations

from dataclasses import dataclass

from .highscores import canonical_key, format_duration


@dataclass(frozen=True)
class ChallengeMeta:
    id: str
    name: str
    tagline: str
    description: str
    metric: str
    lower_is_better: bool
    timed: bool = False


@dataclass
class PuyoChallengeConfig:
    id: str = "free"
    time_limit: int = 120          # seconds (Score Rush, Chain Crucible, Fever Frenzy)
    target_blobs: int = 150        # Pop Blitz target coloured blobs
    ladder_style: str = "timed"    # "timed" | "pieces"
    ladder_budget: int = 45        # starting seconds (timed) or pairs per rung (pieces)
    intensity: str = "normal"      # "gentle" | "normal" | "intense" (Fever Frenzy)
    target_garbage: int = 30       # Garbage Gauntlet target (0 = endless)


@dataclass
class TetrisChallengeConfig:
    id: str = "free"
    time_limit: int = 120          # seconds (Ultra Surge, Line Harvest, Spin Doctor, Combo Tower)
    target_lines: int = 40         # 40-Line Flash, Cheese Carver, Marathon Ascent (0 = endless)
    cheese_height: int = 6         # active garbage height maintained in Cheese Carver


PUYO_CHALLENGES: tuple[ChallengeMeta, ...] = (
    ChallengeMeta("free", "Free Play", "Sandbox, editor & bot",
                  "Unrestricted Live, Paused and Edit modes with undo, chain breakdowns and bot hints.", "score", False),
    ChallengeMeta("score_rush", "Score Rush", "Timed high score",
                  "Rack up the highest total score before the clock hits zero.", "score", False, True),
    ChallengeMeta("chain_crucible", "Chain Crucible", "Biggest single chain",
                  "Build and fire the largest single chain before time runs out (ties break on chain score).", "chain", False, True),
    ChallengeMeta("pop_blitz", "Pop Blitz", "Fastest blob sprint",
                  "Race the clock to pop the target number of coloured blobs as fast as you can.", "time_ms", True),
    ChallengeMeta("chain_ladder", "Chain Ladder", "Climb 1 -> 2 -> 3 -> ...",
                  "Fire a 1-chain, then a 2-chain, then a 3-chain and keep climbing! Each rung grants extra time or pairs.", "rung", False),
    ChallengeMeta("fever_frenzy", "Fever Frenzy", "Survive nuisance rain",
                  "Nuisance trickles in periodically — offset with big chains and survive for top score before time expires.", "score", False, True),
    ChallengeMeta("garbage_gauntlet", "Garbage Gauntlet", "Dig through nuisance",
                  "Carve through layers of nuisance blobs. Fixed target races for fastest time; Endless scores total cleared.", "time_ms", True),
)

TETRIS_CHALLENGES: tuple[ChallengeMeta, ...] = (
    ChallengeMeta("free", "Free Play", "Sandbox, editor & opener trainer",
                  "Unrestricted Live, Paused, Edit and Opening Trainer modes with undo and Tetris AI hints.", "score", False),
    ChallengeMeta("flash_sprint", "40-Line Flash", "Fastest line sprint",
                  "Clear the target number of lines (20, 40, 100 or custom) as fast as possible.", "time_ms", True),
    ChallengeMeta("ultra_surge", "Ultra Surge", "Timed score attack",
                  "Score as many points as possible before the countdown ends.", "score", False, True),
    ChallengeMeta("line_harvest", "Line Harvest", "Most lines on the clock",
                  "Clear as many lines as you can before time runs out.", "lines", False, True),
    ChallengeMeta("cheese_carver", "Cheese Carver", "Downstack sprint",
                  "Dig through messy single-hole garbage lines that keep rising until the target is carved away.", "time_ms", True),
    ChallengeMeta("spin_doctor", "Spin Doctor", "Timed attack & style",
                  "Maximize VS attack sent (T-Spins, Tetrises, Back-to-Backs, Combos and Perfect Clears) on the clock.", "attack", False, True),
    ChallengeMeta("combo_tower", "Combo Tower", "Longest combo chain",
                  "Stack up and unleash the longest consecutive line-clear combo before time expires.", "combo", False, True),
    ChallengeMeta("marathon_ascent", "Marathon Ascent", "Classic speed climb",
                  "Gravity speeds up every 10 lines from Level 1 upward. Survive to target (or endlessly) for top score.", "score", False),
)


def puyo_challenge_meta(cfg: PuyoChallengeConfig) -> ChallengeMeta:
    base = next((c for c in PUYO_CHALLENGES if c.id == cfg.id), PUYO_CHALLENGES[0])
    if cfg.id == "garbage_gauntlet" and cfg.target_garbage <= 0:
        return ChallengeMeta(base.id, base.name, base.tagline, base.description, "garbage", False, False)
    return base


def tetris_challenge_meta(cfg: TetrisChallengeConfig) -> ChallengeMeta:
    return next((c for c in TETRIS_CHALLENGES if c.id == cfg.id), TETRIS_CHALLENGES[0])


def puyo_challenge_name(cfg: PuyoChallengeConfig) -> str:
    if cfg.id == "pop_blitz":
        return f"Pop Blitz ({cfg.target_blobs})"
    if cfg.id == "garbage_gauntlet":
        return f"Garbage Gauntlet ({cfg.target_garbage})" if cfg.target_garbage > 0 else "Garbage Gauntlet (Endless)"
    return puyo_challenge_meta(cfg).name


def tetris_challenge_name(cfg: TetrisChallengeConfig) -> str:
    if cfg.id == "flash_sprint":
        return f"{cfg.target_lines}-Line Flash"
    if cfg.id == "cheese_carver":
        return f"Cheese Carver ({cfg.target_lines}L)"
    if cfg.id == "marathon_ascent":
        return f"Marathon ({cfg.target_lines}L)" if cfg.target_lines > 0 else "Marathon (Endless)"
    return tetris_challenge_meta(cfg).name


def puyo_modifier_scope(
    cfg: PuyoChallengeConfig,
    *,
    cols: int,
    rows: int,
    colors: int,
    first3: int,
    target_points: int,
    fever: bool,
    fall_interval: int,
    no_animations: bool = False,
) -> tuple[dict, str, str]:
    mods: dict = {
        "board": f"{cols}x{rows}",
        "colors": int(colors),
        "first3": int(first3),
        "target_points": int(target_points),
        "fever": bool(fever),
        "fall_interval": int(fall_interval),
    }
    bits: list[str] = []
    if cfg.id in ("score_rush", "chain_crucible", "fever_frenzy"):
        mods["time_limit"] = int(cfg.time_limit)
        bits.append(format_duration(cfg.time_limit))
    if cfg.id == "pop_blitz":
        mods["target_blobs"] = int(cfg.target_blobs)
        bits.append(f"{cfg.target_blobs} blobs")
    if cfg.id == "chain_ladder":
        mods["ladder_style"] = cfg.ladder_style
        mods["ladder_budget"] = int(cfg.ladder_budget)
        bits.append(f"{cfg.ladder_budget}s start" if cfg.ladder_style == "timed" else f"{cfg.ladder_budget} pairs/rung")
    if cfg.id == "fever_frenzy":
        mods["intensity"] = cfg.intensity
        bits.append(cfg.intensity.capitalize())
    if cfg.id == "garbage_gauntlet":
        mods["target_garbage"] = int(cfg.target_garbage)
        bits.append(f"{cfg.target_garbage} garbage" if cfg.target_garbage > 0 else "Endless")
    bits.append(f"{cols}x{rows}")
    bits.append(f"{colors}c")
    if fever:
        bits.append("Fever")
    if target_points != 70:
        bits.append(f"TP {target_points}")
    bits.append(f"fall {fall_interval}f")
    if no_animations:                   # (only named when on: older records keep their key)
        mods["no_animations"] = True
        bits.append("No animations")
    return mods, " · ".join(bits), canonical_key("puyo", cfg.id, mods)


def tetris_modifier_scope(
    cfg: TetrisChallengeConfig,
    *,
    randomizer: str,
    hold: bool,
    next_count: int,
    gravity: float,
    tspin_minis: bool,
    b2b_bonus: int,
    combo_table: str,
    no_animations: bool = False,
) -> tuple[dict, str, str]:
    mods: dict = {
        "randomizer": str(randomizer),
        "hold": bool(hold),
        "next_count": int(next_count),
        "tspin_minis": bool(tspin_minis),
        "b2b_bonus": int(b2b_bonus),
        "combo_table": str(combo_table),
    }
    if cfg.id != "marathon_ascent":
        mods["gravity"] = round(float(gravity), 1)
    bits: list[str] = []
    if cfg.id in ("ultra_surge", "line_harvest", "spin_doctor", "combo_tower"):
        mods["time_limit"] = int(cfg.time_limit)
        bits.append(format_duration(cfg.time_limit))
    if cfg.id in ("flash_sprint", "cheese_carver", "marathon_ascent"):
        mods["target_lines"] = int(cfg.target_lines)
        bits.append(f"{cfg.target_lines} lines" if cfg.target_lines > 0 else "Endless")
    if cfg.id == "cheese_carver":
        mods["cheese_height"] = int(cfg.cheese_height)
        bits.append(f"height {cfg.cheese_height}")
    bits.append("7-bag" if randomizer == "bag" else "Random")
    if not hold:
        bits.append("No hold")
    if next_count != 5:
        bits.append(f"{next_count} next")
    if cfg.id != "marathon_ascent" and round(gravity) != 36:
        bits.append(f"grav {round(gravity)}f")
    if no_animations:                   # (only named when on: older records keep their key)
        mods["no_animations"] = True
        bits.append("No animations")
    return mods, " · ".join(bits), canonical_key("tetris", cfg.id, mods)


def marathon_gravity(level: int) -> float:
    table = (48, 43, 38, 33, 28, 23, 18, 13, 8, 6, 5, 5, 5, 4, 4, 4, 3, 3, 2, 1)
    return float(table[max(0, min(len(table) - 1, level - 1))])
