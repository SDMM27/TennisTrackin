"""Identité P1 / P2 des deux joueurs sur tout le match.

Pendant un échange, chaque joueur reste dans son demi-court : l'identité se décide donc par
**tronçon**, suite de frames où les suivis retenus des deux côtés ne changent pas (coupure aussi
après un trou de plus de `TROU_MAX_S`). Pour chaque tronçon, une seule question : le joueur
proche est-il la même personne que le joueur proche du premier tronçon (« A ») ou l'autre
(« B ») ?

1. **Changements de côté** (logique prioritaire) : les joueurs changent de côté après chaque jeu
   impair d'une manche (1er, 3e, 5e…, compté depuis le début de la manche, dernier jeu compris)
   et, dans un jeu décisif, tous les 6 points. Avec les événements `game` / `set` / `point`
   (vérité terrain, saisie de l'utilisateur ou Lot 9), la parité du nombre de changements avant
   le tronçon donne la réponse.
2. **Apparence** (sans ces événements) : histogramme teinte-saturation du torse (vêtements),
   comparé aux prototypes de A et B accumulés sur les tronçons déjà décidés (distance de
   Bhattacharyya).

P1 est A si `p1_cote_initial = "proche"` (convention par défaut : P1 est le joueur proche au
début de la vidéo), B sinon. `inverser` permet à l'utilisateur de corriger tout le match.
"""

import itertools
from collections.abc import Sequence

import cv2
import numpy as np
import pandas as pd

TROU_MAX_S = 1.0
BINS_H, BINS_S = 16, 8
JEU_DECISIF_TOUS_LES = 6


def histogramme_torse(image_bgr: np.ndarray, boite: Sequence[float]) -> np.ndarray | None:
    """Histogramme HS (normalisé, aplati) du torse : 20-60 % de la hauteur, 60 % central."""
    x1, y1, x2, y2 = boite
    largeur, hauteur = x2 - x1, y2 - y1
    if largeur < 4 or hauteur < 8:
        return None
    xa, xb = int(x1 + 0.2 * largeur), int(x2 - 0.2 * largeur)
    ya, yb = int(y1 + 0.2 * hauteur), int(y1 + 0.6 * hauteur)
    h_img, w_img = image_bgr.shape[:2]
    xa, xb = max(0, xa), min(w_img, xb)
    ya, yb = max(0, ya), min(h_img, yb)
    if xb - xa < 2 or yb - ya < 2:
        return None
    hsv = cv2.cvtColor(image_bgr[ya:yb, xa:xb], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [BINS_H, BINS_S], [0, 180, 0, 256]).ravel()
    total = hist.sum()
    return (hist / total).astype(np.float32) if total > 0 else None


def distance(h1: np.ndarray | None, h2: np.ndarray | None) -> float:
    if h1 is None or h2 is None:
        return 0.5
    return float(cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA))


def changements_de_cote(evenements: Sequence[dict], tiebreak_a: int | None = 6) -> list[int]:
    """Frames où les joueurs changent de côté, d'après les événements `set`, `game`, `point`.

    Les jeux sont comptés depuis le début de leur manche (un jeu hors de toute manche compte
    dans une manche implicite) : changement à la fin de chaque jeu de rang impair. Le jeu de rang
    `2 × tiebreak_a + 1` est un jeu décisif : changement aussi tous les 6 points en son sein.
    Suppose que les jeux d'une manche sont tous annotés depuis son début.
    """
    jeux = sorted((e for e in evenements if e.get("type") == "game"), key=lambda e: e["frame_idx"])
    manches = sorted(
        (e for e in evenements if e.get("type") == "set"), key=lambda e: e["frame_idx"]
    )
    points = sorted(
        (e for e in evenements if e.get("type") == "point"), key=lambda e: e["frame_idx"]
    )

    def manche_de(jeu: dict) -> int:
        for i, m in enumerate(manches):
            if m["frame_idx"] <= jeu["frame_idx"] <= m.get("end_frame_idx", jeu["frame_idx"]):
                return i
        return -1

    changements: list[int] = []
    rang: dict[int, int] = {}
    for jeu in jeux:
        m = manche_de(jeu)
        rang[m] = rang.get(m, 0) + 1
        fin = jeu.get("end_frame_idx", jeu["frame_idx"])
        if tiebreak_a is not None and rang[m] == 2 * tiebreak_a + 1:
            dedans = [p for p in points if jeu["frame_idx"] <= p["frame_idx"] <= fin]
            for k, p in enumerate(dedans[:-1], start=1):
                if k % JEU_DECISIF_TOUS_LES == 0:
                    changements.append(p.get("end_frame_idx", p["frame_idx"]))
        if rang[m] % 2 == 1:
            changements.append(fin)
    return sorted(changements)


def troncons(selection: pd.DataFrame, fps: float) -> list[pd.Index]:
    """Découpe les lignes retenues en tronçons (index des lignes), dans l'ordre des frames."""
    if selection.empty:
        return []
    trou_max = max(1, round(TROU_MAX_S * fps))
    par_frame = selection.pivot_table(
        index="frame_idx", columns="cote", values="track_id", aggfunc="first"
    ).reindex(columns=["proche", "loin"])
    frames = par_frame.index.to_numpy()
    cles = par_frame.fillna(-1).to_numpy()
    coupures = [0]
    dernier: list = [None, None]
    for i in range(len(frames)):
        rupture = i > 0 and frames[i] - frames[i - 1] > trou_max
        for c in (0, 1):
            if cles[i, c] != -1 and dernier[c] is not None and cles[i, c] != dernier[c]:
                rupture = True
        if rupture:
            coupures.append(i)
            dernier = [None, None]
        for c in (0, 1):
            if cles[i, c] != -1:
                dernier[c] = cles[i, c]
    coupures.append(len(frames))
    sortie = []
    for a, b in itertools.pairwise(coupures):
        f0, f1 = frames[a], frames[b - 1]
        sortie.append(
            selection.index[(selection["frame_idx"] >= f0) & (selection["frame_idx"] <= f1)]
        )
    return sortie


def attribuer_identites(
    selection: pd.DataFrame,
    fps: float,
    histogrammes: dict | None = None,
    changements: Sequence[int] | None = None,
    p1_cote_initial: str = "proche",
    inverser: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Ajoute `player_id` aux lignes retenues ; retourne aussi un diagnostic.

    `histogrammes` : `(frame_idx, track_id) -> histogramme` (`histogramme_torse`), facultatif.
    `changements` : frames de changement de côté (`changements_de_cote`) ; None = inconnus.
    """
    df = selection.copy()
    df["player_id"] = pd.Series(dtype=str)
    histogrammes = histogrammes or {}
    proto = {"A": [], "B": []}
    diagnostic = {"n_troncons": 0, "decision": "apparence", "desaccords_apparence": 0}
    if changements is not None:
        diagnostic["decision"] = "changements_de_cote"
    changements = None if changements is None else np.asarray(sorted(changements))

    def hist_moyen(lignes: pd.DataFrame) -> np.ndarray | None:
        hs = [
            histogrammes.get((int(f), None if pd.isna(t) else int(t)))
            for f, t in zip(lignes["frame_idx"], lignes["track_id"], strict=True)
        ]
        hs = [h for h in hs if h is not None]
        return np.mean(hs, axis=0).astype(np.float32) if hs else None

    def moyenne(liste):
        return np.mean(liste, axis=0).astype(np.float32) if liste else None

    phase0 = None
    for index in troncons(df, fps):
        lignes = df.loc[index]
        proche = hist_moyen(lignes[lignes["cote"] == "proche"])
        loin = hist_moyen(lignes[lignes["cote"] == "loin"])
        a, b = moyenne(proto["A"]), moyenne(proto["B"])
        meme_apparence = None
        if a is not None or b is not None:
            meme = distance(proche, a) + distance(loin, b)
            croise = distance(proche, b) + distance(loin, a)
            meme_apparence = meme <= croise
        if changements is not None:
            phase = int(np.searchsorted(changements, lignes["frame_idx"].min(), side="right")) % 2
            if phase0 is None:
                phase0 = phase
            proche_est_a = phase == phase0
            if meme_apparence is not None and meme_apparence != proche_est_a:
                diagnostic["desaccords_apparence"] += 1
        else:
            proche_est_a = True if meme_apparence is None else meme_apparence
        diagnostic["n_troncons"] += 1
        for h, personne_proche in ((proche, True), (loin, False)):
            if h is not None:
                proto["A" if personne_proche == proche_est_a else "B"].append(h)
        a_est_p1 = (p1_cote_initial == "proche") != inverser
        id_proche = "P1" if proche_est_a == a_est_p1 else "P2"
        id_loin = "P2" if id_proche == "P1" else "P1"
        df.loc[index, "player_id"] = np.where(lignes["cote"] == "proche", id_proche, id_loin)
    return df, diagnostic
