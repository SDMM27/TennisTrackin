"""Sélection, identité et sortie `players.csv` des joueurs (Lot 5)."""

import numpy as np
import pandas as pd
import pytest

from tennisvision.joueurs import COLONNES_PLAYERS, appliquer_pose, construire_players
from tennisvision.joueurs.identite import (
    attribuer_identites,
    changements_de_cote,
    histogramme_torse,
    troncons,
)
from tennisvision.joueurs.minimap import dessiner_minimap
from tennisvision.joueurs.pose import pieds_par_chevilles
from tennisvision.joueurs.selection import (
    ajouter_pieds,
    dans_court_etendu,
    selectionner,
)
from tennisvision.schemas import L, Wd

# Homographie simple : 1 px = 2 cm, origine du court au pixel (1000, 1000)
ECHELLE = 50.0
H = np.array([[1 / ECHELLE, 0, -1000 / ECHELLE], [0, 1 / ECHELLE, -1000 / ECHELLE], [0, 0, 1]])
SEGMENTS = [(0, None, H)]


def boite_au_sol(x_m, y_m, hauteur_px=80, largeur_px=30):
    """Boîte (x1, y1, x2, y2) dont le milieu du bas est au point (x_m, y_m) du court."""
    px, py = 1000 + x_m * ECHELLE, 1000 + y_m * ECHELLE
    return px - largeur_px / 2, py - hauteur_px, px + largeur_px / 2, py


def tracks_synthetiques(n=60):
    """Deux joueurs mobiles, un juge de ligne immobile derrière le fond loin, un ramasseur
    au poteau, un spectateur hors du court étendu."""
    lignes = []
    for f in range(n):
        personnes = {
            1: (np.sin(f / 5) * 3, L + 0.5 + np.cos(f / 7)),  # joueur proche
            2: (np.cos(f / 6) * 3, -L - 1 + np.sin(f / 4)),  # joueur loin
            3: (Wd + 1.0, -L - 3.5),  # juge de ligne, immobile
            4: (6.8, 0.3 + 0.01 * (f % 2)),  # ramasseur au filet
            5: (Wd + 6, 2.0 + f * 0.05),  # spectateur
        }
        for tid, (x, y) in personnes.items():
            x1, y1, x2, y2 = boite_au_sol(x, y)
            lignes.append(
                {
                    "frame_idx": f,
                    "t_ms": f * 40.0,
                    "track_id": tid,
                    "cls": 0,
                    "label": "person",
                    "conf": 0.9,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                }
            )
    colonnes = ["frame_idx", "t_ms", "track_id", "cls", "label", "conf", "x1", "y1", "x2", "y2"]
    df = pd.DataFrame(lignes, columns=colonnes)
    df["track_id"] = df["track_id"].astype("Int64")
    return df


def test_pieds_projetes():
    df = ajouter_pieds(tracks_synthetiques(3), SEGMENTS)
    j1 = df[df["track_id"] == 1].iloc[0]
    assert j1["foot_x_m"] == pytest.approx(0.0, abs=1e-6)
    assert j1["foot_y_m"] == pytest.approx(L + 1.5, abs=1e-6)
    sans = ajouter_pieds(tracks_synthetiques(3), [(10, 20, H)])
    assert sans["foot_x_m"].isna().all()


def test_court_etendu():
    assert dans_court_etendu([0, Wd + 1.9, 0], [L + 3.9, 0, -L - 3.9]).all()
    assert not dans_court_etendu([Wd + 2.1], [0])[0]
    assert not dans_court_etendu([0], [L + 4.1])[0]


def test_selection_garde_les_deux_joueurs():
    retenus = selectionner(ajouter_pieds(tracks_synthetiques(), SEGMENTS))
    assert set(retenus["track_id"]) == {1, 2}
    assert retenus.groupby("frame_idx").size().eq(2).all()
    assert set(retenus[retenus["track_id"] == 1]["cote"]) == {"proche"}


def test_selection_vide():
    vide = tracks_synthetiques(0)
    assert selectionner(ajouter_pieds(vide, SEGMENTS)).empty


def test_changements_de_cote(evenement):
    manche1 = evenement("set", 0, end_frame_idx=1000, end_t_ms=1000, winner_id="P1")
    jeux = [
        evenement("game", 100 * i, end_frame_idx=100 * i + 90, end_t_ms=1.0, winner_id="P1")
        for i in range(4)
    ]
    # Après les jeux 1 et 3 de la manche
    assert changements_de_cote([manche1, *jeux]) == [90, 290]
    manche2 = evenement("set", 2000, end_frame_idx=3000, end_t_ms=1.0, winner_id="P1")
    jeu_m2 = evenement("game", 2100, end_frame_idx=2190, end_t_ms=1.0, winner_id="P1")
    assert changements_de_cote([manche1, *jeux, manche2, jeu_m2]) == [90, 290, 2190]


def test_changements_jeu_decisif(evenement):
    manche = evenement("set", 0, end_frame_idx=100_000, end_t_ms=1.0, winner_id="P1")
    jeux = [
        evenement("game", 1000 * i, end_frame_idx=1000 * i + 900, end_t_ms=1.0, winner_id="P1")
        for i in range(13)
    ]
    points = [
        evenement(
            "point",
            12_000 + 50 * k,
            end_frame_idx=12_000 + 50 * k + 40,
            end_t_ms=1.0,
            winner_id="P1",
        )
        for k in range(14)
    ]
    changements = changements_de_cote([manche, *jeux, *points], tiebreak_a=6)
    # Jeux impairs 1..13 + tous les 6 points du jeu décisif (après les points 6 et 12)
    assert 12_000 + 50 * 5 + 40 in changements and 12_000 + 50 * 11 + 40 in changements
    assert changements[-1] == 12_900


def _selection_deux_troncons(inverse_second=True):
    """Tronçon 1 (frames 0-9) : suivis 1 proche, 2 loin ; tronçon 2 (frames 100-109) : suivis
    3 et 4, après un changement de côté (la personne du suivi 1 est le suivi 4, loin)."""
    lignes = []
    for f in range(10):
        lignes += [(f, 1, "proche"), (f, 2, "loin")]
    for f in range(100, 110):
        lignes += [(f, 3, "proche"), (f, 4, "loin")]
    df = pd.DataFrame(lignes, columns=["frame_idx", "track_id", "cote"])
    df["track_id"] = df["track_id"].astype("Int64")
    rouge, bleu = np.zeros(128, np.float32), np.zeros(128, np.float32)
    rouge[3], bleu[90] = 1, 1
    histos = {}
    for f, t, cote in lignes:
        personne_a = (t in (1, 4)) if inverse_second else (t in (1, 3))
        histos[(f, t)] = rouge if personne_a else bleu
    return df, histos


def test_troncons():
    df, _ = _selection_deux_troncons()
    morceaux = troncons(df, fps=25)
    assert [len(m) for m in morceaux] == [20, 20]


def test_identite_par_apparence():
    df, histos = _selection_deux_troncons()
    sortie, diag = attribuer_identites(df, 25, histos)
    p1 = set(sortie[sortie["player_id"] == "P1"]["track_id"])
    assert p1 == {1, 4} and diag["decision"] == "apparence"
    inverse, _ = attribuer_identites(df, 25, histos, inverser=True)
    assert set(inverse[inverse["player_id"] == "P1"]["track_id"]) == {2, 3}
    loin, _ = attribuer_identites(df, 25, histos, p1_cote_initial="loin")
    assert set(loin[loin["player_id"] == "P1"]["track_id"]) == {2, 3}


def test_identite_par_changement_de_cote_prime():
    df, histos = _selection_deux_troncons(inverse_second=False)  # apparence trompeuse
    sortie, diag = attribuer_identites(df, 25, histos, changements=[50])
    assert set(sortie[sortie["player_id"] == "P1"]["track_id"]) == {1, 4}
    assert diag["decision"] == "changements_de_cote" and diag["desaccords_apparence"] == 1


def test_histogramme_torse():
    image = np.zeros((100, 100, 3), np.uint8)
    image[:, :, 2] = 200  # rouge
    h = histogramme_torse(image, (10, 10, 60, 90))
    assert h is not None and h.sum() == pytest.approx(1.0)
    assert histogramme_torse(image, (10, 10, 12, 12)) is None


def test_construire_players_respecte_le_contrat():
    table, diag = construire_players(tracks_synthetiques(), SEGMENTS, fps=25)
    assert tuple(table.columns) == COLONNES_PLAYERS
    assert set(table["player_id"]) == {"P1", "P2"}
    assert (table[table["player_id"] == "P1"]["track_id"] == 1).all()
    assert diag["n_frames_deux_joueurs"] == 60
    kp = np.zeros((17, 3))
    kp[:, 2] = 0.9
    kp[15, :2] = (1000, 1100)
    kp[16, :2] = (1010, 1100)
    appliquer_pose(table, 0, kp, H)
    assert table.at[0, "kp15_c"] == pytest.approx(0.9)
    assert table.at[0, "foot_x_m"] == pytest.approx(0.1)
    assert table.at[0, "foot_y_m"] == pytest.approx(2.0)


def test_pieds_par_chevilles():
    kp = np.zeros((17, 3))
    kp[15] = (10, 20, 0.9)
    kp[16] = (30, 20, 0.2)
    assert pieds_par_chevilles(kp) is None
    kp[16, 2] = 0.8
    assert pieds_par_chevilles(kp) == (20.0, 20.0)
    assert pieds_par_chevilles(None) is None


def test_minimap():
    image = np.zeros((720, 1280, 3), np.uint8)
    dessiner_minimap(image, {"P1": (0.0, L), "P2": (1.0, -L), "X": (np.nan, 0)})
    assert image[:300, -200:].any() and not image[400:, :600].any()
