"""Diplomacy messages (Peskov et al. 2020), one per row.

Get the data from https://github.com/DenisPeskoff/2020_acl_diplomacy (CC-BY-4.0):
put train.jsonl, validation.jsonl and test.jsonl in data/raw/diplomacy/.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).parents[1] / "data" / "raw" / "diplomacy"
SPLITS = ("train", "validation", "test")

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
    messages["previous"] = (
        messages.groupby([messages["game"], pair])["text"].shift().fillna("")
    )
    return messages
