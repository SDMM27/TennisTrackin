"""Sélection des 2 joueurs parmi toutes les personnes suivies, grâce à la calibration du court.

Le point au sol d'une personne est le milieu du bas de sa boîte (ou le milieu des chevilles
quand la pose est connue), projeté sur le court par l'homographie du segment valide. Une
personne n'est candidate que si ce point tombe dans le **court étendu** : 4 m derrière chaque
ligne de fond, 2 m au-delà de chaque couloir. Dans chaque demi-court (proche : y > 0, loin :
y < 0), on retient au plus une personne par frame, celle dont le suivi a le meilleur score :

- présence : part des frames de l'intervalle où le suivi est candidat de ce côté ;
- mobilité : écart-type de sa position au sol (un joueur se déplace ; juge de ligne, ramasseur
  accroupi ou arbitre bougent peu), plafonné à 1 m ;
- pénalité de position : distance (m) au rectangle de simple prolongé de 3 m derrière le fond,
  où se tient un joueur ; un ramasseur au poteau du filet ou un juge de fond en sont loin.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from tennisvision.schemas import L, Wd, Ws

MARGE_FOND_M = 4.0
MARGE_COTE_M = 2.0
RECUL_JOUEUR_M = 3.0  # un joueur se tient jusqu'à ~3 m derrière sa ligne de fond
MOBILITE_PLAFOND_M = 1.0
POIDS_PENALITE = 0.5

Segment = tuple[int, int | None, np.ndarray]  # (début, fin incluse ou None, H image -> court)


def segments_court(court: dict) -> list[Segment]:
    """Segments d'un `court.json` : (début, fin, homographie image → court)."""
    return [
        (s["valid_from_frame"], s.get("valid_to_frame"), np.asarray(s["homography"], dtype=float))
        for s in court.get("segments", [])
    ]


def homographie_a(segments: Sequence[Segment], frame_idx: int) -> np.ndarray | None:
    for debut, fin, h in segments:
        if debut <= frame_idx and (fin is None or frame_idx <= fin):
            return h
    return None


def projeter(h: np.ndarray, x, y) -> tuple[np.ndarray, np.ndarray]:
    """Image (px) → court (m), vectorisé."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    p = np.stack([x, y, np.ones_like(x)]).reshape(3, -1)
    q = h @ p
    with np.errstate(divide="ignore", invalid="ignore"):
        return (q[0] / q[2]).reshape(x.shape), (q[1] / q[2]).reshape(x.shape)


def ajouter_pieds(tracks: pd.DataFrame, segments: Sequence[Segment]) -> pd.DataFrame:
    """Ajoute `foot_x_m`, `foot_y_m` (milieu du bas de la boîte projeté ; NaN sans segment)."""
    df = tracks.copy()
    df["foot_x_m"] = np.nan
    df["foot_y_m"] = np.nan
    if df.empty:
        return df
    for debut, fin, h in segments:
        sel = df["frame_idx"] >= debut
        if fin is not None:
            sel &= df["frame_idx"] <= fin
        if not sel.any():
            continue
        x, y = projeter(h, (df.loc[sel, "x1"] + df.loc[sel, "x2"]) / 2, df.loc[sel, "y2"])
        df.loc[sel, "foot_x_m"] = x
        df.loc[sel, "foot_y_m"] = y
    return df


def dans_court_etendu(x, y) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return (np.abs(x) <= Wd + MARGE_COTE_M) & (np.abs(y) <= L + MARGE_FOND_M)


def penalite_position(x, y) -> np.ndarray:
    """Distance (m) au rectangle où se tient un joueur (simple, prolongé derrière le fond)."""
    dx = np.maximum(0.0, np.abs(np.asarray(x, dtype=float)) - Ws)
    dy = np.maximum(0.0, np.abs(np.asarray(y, dtype=float)) - (L + RECUL_JOUEUR_M))
    return np.hypot(dx, dy)


def selectionner(tracks: pd.DataFrame) -> pd.DataFrame:
    """Lignes retenues (au plus une par frame et par côté), avec une colonne `cote`.

    `tracks` : colonnes de `tracks.csv` plus `foot_x_m`, `foot_y_m` (`ajouter_pieds`). Les
    détections sans `track_id` forment chacune leur propre suivi.
    """
    colonnes = [*tracks.columns, "cote", "score_selection"]
    if tracks.empty:
        return pd.DataFrame(columns=colonnes)
    df = tracks[dans_court_etendu(tracks["foot_x_m"], tracks["foot_y_m"])].copy()
    if df.empty:
        return pd.DataFrame(columns=colonnes)
    df["cote"] = np.where(df["foot_y_m"] > 0, "proche", "loin")
    suivi = (
        df["track_id"]
        .astype("Int64")
        .astype("float")
        .fillna(-1 - pd.Series(range(len(df)), index=df.index))
    )
    df["_suivi"] = suivi
    n_frames = max(1, tracks["frame_idx"].nunique())
    stats = df.groupby(["_suivi", "cote"]).agg(
        n=("frame_idx", "nunique"), sx=("foot_x_m", "std"), sy=("foot_y_m", "std")
    )
    stats["presence"] = stats["n"] / n_frames
    stats["mobilite"] = (
        np.minimum(np.hypot(stats["sx"].fillna(0), stats["sy"].fillna(0)), MOBILITE_PLAFOND_M)
        / MOBILITE_PLAFOND_M
    )
    df = df.join(stats[["presence", "mobilite"]], on=["_suivi", "cote"])
    df["score_selection"] = (
        df["presence"]
        + df["mobilite"]
        - POIDS_PENALITE * penalite_position(df["foot_x_m"], df["foot_y_m"])
    )
    meilleurs = df.sort_values("score_selection", ascending=False, kind="stable").drop_duplicates(
        ["frame_idx", "cote"]
    )
    return meilleurs.drop(columns=["_suivi", "presence", "mobilite"]).sort_values(
        ["frame_idx", "cote"]
    )[colonnes]
