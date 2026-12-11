"""MU3D statements, one per row."""

from pathlib import Path

import pandas as pd

CODEBOOK = Path(__file__).parents[1] / "data" / "raw" / "MU3D Codebook.txt"


def load() -> pd.DataFrame:
    """Return the 318 usable statements, with y = 1 for a lie."""
    raw = pd.read_csv(CODEBOOK, sep="\t", encoding="cp1252")

    statements = pd.DataFrame(
        {
            "row_id": raw["VideoID"],
            "speaker": raw["VideoID"].str[:5],
            "valence": raw["Valence"],  # 1 = positive
            "y": 1 - raw["Veracity"],  # Veracity: 1 = truth
            "text": raw["Transcription"],
        }
    )

    # One of WM017's positive statements is a copy of a negative one.
    contaminated = statements["speaker"].eq("WM017") & statements["valence"].eq(1)
    return statements[~contaminated].reset_index(drop=True)
