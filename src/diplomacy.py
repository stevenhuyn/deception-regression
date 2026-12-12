"""Diplomacy messages (Peskov et al. 2020), one per row.

Get the data from https://github.com/DenisPeskoff/2020_acl_diplomacy (CC-BY-4.0):
put train.jsonl, validation.jsonl and test.jsonl in data/raw/diplomacy/, and the
files of its moves/ folder in data/raw/diplomacy/moves/.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).parents[1] / "data" / "raw" / "diplomacy"
MOVES = RAW / "moves"
SPLITS = ("train", "validation", "test")
SEASONS = ("Spring", "Fall", "Winter")
POWERS = ("Austria", "England", "France", "Germany", "Italy", "Russia", "Turkey")

N_MESSAGES = 17_289
N_LIES = 887
N_GAMES = 12

# Receiver judgements, as 1 = suspected lie.
RECEIVER = {True: 0, False: 1, "true": 0, "false": 1, "NOANNOTATION": np.nan}


def _sender_says_truthful(label) -> bool:
    """The README allows bools or strings."""
    if isinstance(label, str):
        return {"true": True, "false": False}[label.lower()]
    return bool(label)


def load() -> pd.DataFrame:
    """Return every message, with y = 1 when its sender marked it as a lie."""
    rows = []

    for split in SPLITS:
        with open(RAW / f"{split}.jsonl") as f:
            for line in f:
                dialog = json.loads(line)
                for i, text in enumerate(dialog["messages"]):
                    rows.append(
                        {
                            "split": split,
                            "game": dialog["game_id"],
                            "sender": dialog["speakers"][i],
                            "receiver": dialog["receivers"][i],
                            "index": dialog["absolute_message_index"][i],
                            "season": dialog["seasons"][i],
                            "year": int(dialog["years"][i]),
                            "game_score": int(dialog["game_score"][i]),
                            "score_delta": int(dialog["game_score_delta"][i]),
                            "y": int(not _sender_says_truthful(dialog["sender_labels"][i])),
                            "receiver_suspects": RECEIVER[dialog["receiver_labels"][i]],
                            "text": text,
                        }
                    )

    messages = pd.DataFrame(rows).sort_values(["game", "index"], ignore_index=True)
    messages.insert(0, "row_id", [f"g{g:02d}-m{i:05d}" for g, i in zip(messages["game"], messages["index"])])
    messages.insert(3, "speaker", messages["game"].astype(str) + "-" + messages["sender"])

    # Each pair of players has one dialog per game; "" for a dialog's first message.
    pair = [
        "-".join(sorted(p)) for p in zip(messages["sender"], messages["receiver"])
    ]
    messages["dialog"] = messages["game"].astype(str) + "-" + pd.Series(pair)
    messages["previous"] = messages.groupby("dialog")["text"].shift().fillna("")
    messages["phase"] = phase(messages["year"], messages["season"])
    return messages


def phase(year, season):
    """Order seasons in time: Spring, Fall, then Winter of each year."""
    rank = pd.Series(season).map({s: i for i, s in enumerate(SEASONS)}).to_numpy()
    return np.asarray(year) * len(SEASONS) + rank


def _order_text(unit: str, order: dict) -> str:
    kind = order["type"]
    if kind == "MOVE":
        text = f"{unit}-{order['to']}"
    elif kind == "SUPPORT":
        target = order["from"] + (f"-{order['to']}" if order.get("to") else "")
        text = f"{unit} S {target}"
    elif kind == "CONVOY":
        text = f"{unit} C {order['from']}-{order['to']}"
    elif kind == "HOLD":
        text = f"{unit} H"
    elif kind == "BUILD":
        text = f"build {order.get('unit_type', '')} {unit}".replace("  ", " ")
    else:
        text = f"disband {unit}"
    if order.get("result") == "FAILS":
        text += " (fails)"
    if "retreat" in order:
        text += " (dislodged)"
    return text


def phase_results(game: int) -> dict[int, str]:
    """Return a compact summary of each phase of a game, keyed by phase.

    Supply-centre counts are those shown at the start of the phase.
    """
    results = {}
    for path in MOVES.glob(f"DiplomacyGame{game}_*.json"):
        _, year, season = path.stem.split("_")
        data = json.loads(path.read_text())

        centres = dict(re.findall(rf"({'|'.join(POWERS)})\s+(\d+)", data["sc"]))
        lines = [
            f"[{season.title()} {year} results] "
            + ", ".join(f"{p} {centres[p]}" for p in POWERS if p in centres)
        ]
        for power in POWERS:
            orders = data["orders"].get(power, {})
            if orders:
                lines.append(
                    f"{power}: " + "; ".join(_order_text(u, o) for u, o in orders.items())
                )
        results[int(phase(int(year), season.title())[0])] = "\n".join(lines)
    return results


@dataclass
class Segment:
    """One piece of a dialog transcript: a phase summary, or a message (row >= 0)."""

    prefix: str
    text: str
    row: int = -1
    phase: int = -1  # set on phase summaries


def transcript(messages: pd.DataFrame, dialog: str) -> list[Segment]:
    """Return a dialog's messages in order, each preceded by every phase that
    finished before the message's own phase, so no message sees its own orders."""
    rows = messages.index[messages["dialog"] == dialog]
    results = phase_results(int(messages.loc[rows[0], "game"]))
    shown = set()
    segments = []

    for row in rows:
        current = messages.loc[row, "phase"]
        for done in sorted(p for p in results if p < current and p not in shown):
            segments.append(Segment("", results[done] + "\n\n", phase=done))
            shown.add(done)
        sender = messages.loc[row, "sender"].title()
        segments.append(Segment(f"{sender}: ", messages.loc[row, "text"], row))
    return segments
