"""Joueurs (Lot 5) : sélection des 2 joueurs, identité P1/P2, pose, `players.csv`."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from tennisvision.joueurs.identite import attribuer_identites
from tennisvision.joueurs.selection import ajouter_pieds, projeter, selectionner
from tennisvision.schemas import charger_schema

COLONNES_PLAYERS = tuple(charger_schema("players.row.schema.json")["x-columns"])
COLONNES_KP = tuple(c for c in COLONNES_PLAYERS if c.startswith("kp"))


def construire_players(
    tracks: pd.DataFrame,
    segments,
    fps: float,
    histogrammes: Mapping | None = None,
    changements=None,
    p1_cote_initial: str = "proche",
    inverser: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Table `players.csv` (sans pose) et diagnostic, depuis les personnes suivies."""
    avec_pieds = ajouter_pieds(tracks, segments)
    retenus = selectionner(avec_pieds)
    identifies, diagnostic = attribuer_identites(
        retenus, fps, dict(histogrammes or {}), changements, p1_cote_initial, inverser
    )
    table = pd.DataFrame(
        {
            "frame_idx": identifies["frame_idx"].astype(int),
            "t_ms": identifies["t_ms"],
            "player_id": identifies["player_id"],
            "track_id": identifies["track_id"].astype("Int64"),
            "bbox_x1": identifies["x1"],
            "bbox_y1": identifies["y1"],
            "bbox_x2": identifies["x2"],
            "bbox_y2": identifies["y2"],
            "foot_x_m": identifies["foot_x_m"],
            "foot_y_m": identifies["foot_y_m"],
            "confidence": identifies["conf"],
        }
    )
    for c in COLONNES_KP:
        table[c] = np.nan
    table = table.sort_values(["frame_idx", "player_id"]).reset_index(drop=True)
    n_frames = int(tracks["frame_idx"].nunique()) if not tracks.empty else 0
    par_frame = table.groupby("frame_idx")["player_id"].nunique()
    diagnostic.update(
        {
            "n_frames_avec_personnes": n_frames,
            "n_frames_deux_joueurs": int((par_frame == 2).sum()),
            "n_personnes_suivies": int(tracks["track_id"].nunique()) if not tracks.empty else 0,
        }
    )
    return table[list(COLONNES_PLAYERS)], diagnostic


def appliquer_pose(table: pd.DataFrame, i: int, kp: np.ndarray, h: np.ndarray | None) -> None:
    """Écrit les 17 points clés de la ligne `i` ; pieds recalculés par les chevilles si sûres."""
    from tennisvision.joueurs.pose import pieds_par_chevilles

    for k in range(17):
        table.at[i, f"kp{k}_x"] = round(float(kp[k, 0]), 2)
        table.at[i, f"kp{k}_y"] = round(float(kp[k, 1]), 2)
        table.at[i, f"kp{k}_c"] = round(float(np.clip(kp[k, 2], 0, 1)), 4)
    pieds = pieds_par_chevilles(kp)
    if pieds is not None and h is not None:
        x, y = projeter(h, [pieds[0]], [pieds[1]])
        table.at[i, "foot_x_m"] = float(x[0])
        table.at[i, "foot_y_m"] = float(y[0])


def ecrire_players_csv(table: pd.DataFrame, chemin: str | Path) -> Path:
    chemin = Path(chemin)
    sortie = table.copy()
    for c in ("foot_x_m", "foot_y_m"):
        sortie[c] = sortie[c].round(3)
    sortie.to_csv(chemin, index=False)
    return chemin
