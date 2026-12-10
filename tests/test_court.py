"""Calibration du court (Lot 5) sur des images et vidéos synthétiques de géométrie connue."""

import json
from fractions import Fraction
from typing import ClassVar

import av
import cv2
import numpy as np
import pytest

from tennisvision.cli import main
from tennisvision.court.calibration import (
    LIGNES_M,
    Calibration,
    calibrer_coins,
    calibrer_image,
)
from tennisvision.court.lignes import detecter_droites, masque_lignes
from tennisvision.court.video import calibrer_video, ecrire_court_json
from tennisvision.io.video import lire_frames
from tennisvision.schemas import COURT_KEYPOINTS_M, L, Wd
from tennisvision.validate import valider_fichier

# Coins du double (loin-gauche, loin-droite, près-droite, près-gauche) dans l'image
VUE_TV = ((1280, 720), [(390, 240), (890, 240), (1195, 650), (85, 650)])
VUE_TELEPHONE = ((1920, 1080), [(640, 420), (1280, 420), (1830, 1010), (90, 1010)])


def matrice(vue) -> np.ndarray:
    court = np.array([[-Wd, -L], [Wd, -L], [Wd, L], [-Wd, L]], dtype=np.float32)
    return cv2.getPerspectiveTransform(court, np.array(vue[1], dtype=np.float32))


def image_court(vue, decalage=(0, 0), joueur=None) -> np.ndarray:
    """Court en herbe à bandes, lignes blanches, filet, palissade et panneau (distracteurs)."""
    (largeur, hauteur), _ = vue
    image = np.zeros((hauteur, largeur, 3), np.uint8)
    image[:] = (60, 140, 70)
    for x in range(0, largeur, 80):  # bandes de tonte
        image[:, x : x + 40] = (70, 155, 80)
    g = matrice(vue)
    g = np.array([[1, 0, decalage[0]], [0, 1, decalage[1]], [0, 0, 1]]) @ g
    epaisseur = max(2, hauteur // 240)
    for (x1, y1), (x2, y2) in LIGNES_M.values():
        p = cv2.perspectiveTransform(np.array([[[x1, y1], [x2, y2]]], np.float32), g)[0]
        cv2.line(
            image,
            tuple(p[0].round().astype(int)),
            tuple(p[1].round().astype(int)),
            (235, 235, 235),
            epaisseur,
            cv2.LINE_AA,
        )
    # Filet : bande blanche et poteaux
    filet = cv2.perspectiveTransform(np.array([[[-Wd - 0.9, 0], [Wd + 0.9, 0]]], np.float32), g)[0]
    a, b = filet.round().astype(int)
    cv2.line(image, (a[0], a[1] - hauteur // 14), (b[0], b[1] - hauteur // 14), (240, 240, 240), 3)
    cv2.rectangle(image, (a[0], a[1] - hauteur // 14), (b[0], b[1]), (40, 40, 40), 1)
    # Palissade et panneau clair en haut
    cv2.line(image, (0, hauteur // 10), (largeur, hauteur // 10), (230, 230, 230), 2)
    cv2.rectangle(
        image, (largeur // 3, hauteur // 30), (largeur // 2, hauteur // 15), (250, 250, 250), -1
    )
    if joueur is not None:
        x, y = joueur
        cv2.rectangle(image, (x - 15, y - 80), (x + 15, y), (30, 30, 200), -1)
    return image


def erreur_points_cles_px(cal: Calibration, vue, decalage=(0, 0)) -> float:
    g = np.array([[1, 0, decalage[0]], [0, 1, decalage[1]], [0, 0, 1]]) @ matrice(vue)
    vrais = cv2.perspectiveTransform(np.array([COURT_KEYPOINTS_M], np.float32), g)[0]
    return float(np.max(np.linalg.norm(cal.projeter_image(COURT_KEYPOINTS_M) - vrais, axis=1)))


def ecrire_mp4(chemin, images, fps=25):
    container = av.open(str(chemin), "w")
    stream = container.add_stream("libx264", rate=fps)
    stream.height, stream.width = images[0].shape[:2]
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "12", "preset": "veryfast"}
    for i, image in enumerate(images):
        frame = av.VideoFrame.from_ndarray(image, format="bgr24")
        frame.pts = i
        frame.time_base = Fraction(1, fps)
        for paquet in stream.encode(frame):
            container.mux(paquet)
    for paquet in stream.encode(None):
        container.mux(paquet)
    container.close()
    return chemin


def test_masque_et_droites():
    image = image_court(VUE_TV)
    masque = masque_lignes(image)
    assert 0.005 < (masque > 0).mean() < 0.2
    horizontales, verticales = detecter_droites(masque)
    assert len(horizontales) >= 4 and len(verticales) >= 4
    assert all(abs(d.angle_deg) < 25 for d in horizontales)


@pytest.mark.parametrize("vue", [VUE_TV, VUE_TELEPHONE], ids=["tv", "telephone"])
def test_calibration_retrouve_la_geometrie(vue):
    cal = calibrer_image(image_court(vue))
    assert cal is not None and cal.fiable
    assert cal.confiance > 0.9
    assert erreur_points_cles_px(cal, vue) < 1.5
    # Homographie du contrat (image -> court) : les points clés vrais reviennent au modèle
    vrais = cv2.perspectiveTransform(np.array([COURT_KEYPOINTS_M], np.float32), matrice(vue))[0]
    erreurs_cm = (
        np.linalg.norm(cal.projeter_court(vrais) - np.array(COURT_KEYPOINTS_M), axis=1) * 100
    )
    assert np.median(erreurs_cm) < 3


def test_keypoints_hors_image_sont_nuls():
    (largeur, hauteur), coins = VUE_TELEPHONE
    vue = ((largeur, hauteur), [coins[0], coins[1], (2100, 1300), (-200, 1300)])
    cal = Calibration(matrice(vue), (largeur, hauteur), 1.0, 0.0)
    points = cal.keypoints_px()
    assert points[2] is None and points[3] is None  # fond proche hors de l'image
    assert points[0] is not None


def test_image_sans_court():
    image = np.full((360, 640, 3), (60, 140, 70), np.uint8)
    assert calibrer_image(image) is None


def test_coins_manuels_affines():
    image = image_court(VUE_TV)
    (largeur, hauteur), coins = VUE_TV
    bruites = (np.array(coins) + np.array([[4, -3], [-3, 4], [5, 2], [-4, -5]])).tolist()
    cal = calibrer_coins(bruites, "doubles", image, (largeur, hauteur))
    assert cal.source == "user"
    assert erreur_points_cles_px(cal, VUE_TV) < 1.5
    brut = calibrer_coins(bruites, "doubles", None, (largeur, hauteur))
    assert erreur_points_cles_px(brut, VUE_TV) > 2


def _video_qui_bouge(tmp_path, n=40, bascule=20):
    images = [
        image_court(VUE_TV, (0, 0) if i < bascule else (60, 25), joueur=(600 + 5 * i, 600))
        for i in range(n)
    ]
    return ecrire_mp4(tmp_path / "court.mp4", images)


def test_video_derive_donne_deux_segments(tmp_path):
    chemin = _video_qui_bouge(tmp_path)
    resultat = calibrer_video(chemin, pas_s=0.2)  # contrôle toutes les 5 frames
    assert len(resultat.segments) == 2
    (d1, f1, cal1), (d2, f2, cal2) = resultat.segments
    assert d1 == 0 and f2 is None and d2 == f1 + 1
    assert 15 <= f1 <= 20
    assert erreur_points_cles_px(cal1, VUE_TV) < 2
    assert erreur_points_cles_px(cal2, VUE_TV, (60, 25)) < 2
    sortie = ecrire_court_json(resultat, tmp_path / "court.json")
    assert valider_fichier(sortie) == []


def test_video_sans_court_demande_les_coins(tmp_path):
    images = [np.full((180, 320, 3), 90, np.uint8) for _ in range(10)]
    chemin = ecrire_mp4(tmp_path / "vide.mp4", images)
    resultat = calibrer_video(chemin, pas_s=0.2)
    assert resultat.segments == [] and resultat.besoin_coins
    assert "court_corners" in resultat.message
    assert ecrire_court_json(resultat, tmp_path / "court.json") is None


@pytest.mark.parametrize("forcer", [False, True])
def test_video_sans_lignes_avec_coins_manuels(tmp_path, forcer):
    images = [np.full((180, 320, 3), 90, np.uint8) for _ in range(10)]
    chemin = ecrire_mp4(tmp_path / "vide.mp4", images)
    match = tmp_path / "match.json"
    coins = [[60, 40], [260, 40], [300, 170], [20, 170]]
    match.write_text(json.dumps({"court_corners": {"px": coins, "kind": "doubles"}}))
    resultat = calibrer_video(chemin, pas_s=0.2, match_json=match, forcer_manuel=forcer)
    assert len(resultat.segments) == 1
    debut, fin, cal = resultat.segments[0]
    assert debut == 0 and fin is None and cal.source == "user"
    assert ecrire_court_json(resultat, tmp_path / "court.json") is not None


def test_lire_frames(tmp_path):
    chemin = _video_qui_bouge(tmp_path, n=12, bascule=99)
    lues = list(lire_frames(chemin, [9, 2, 5]))
    assert [f.idx for f in lues] == [2, 5, 9]
    with pytest.raises(ValueError):
        list(lire_frames(chemin, [12]))


def test_cli_court_calibrate(tmp_path, capsys):
    chemin = _video_qui_bouge(tmp_path, n=10, bascule=99)
    sortie = tmp_path / "c.json"
    assert main(["court", "calibrate", str(chemin), "-o", str(sortie), "--step", "0.2"]) == 0
    doc = json.loads(sortie.read_text(encoding="utf-8"))
    assert doc["segments"][0]["source"] == "auto"
    vide = ecrire_mp4(tmp_path / "vide.mp4", [np.full((180, 320, 3), 90, np.uint8)] * 5)
    assert main(["court", "calibrate", str(vide), "-o", str(tmp_path / "x.json")]) == 3
    assert not (tmp_path / "x.json").exists()


class FauxTrackerJoueurs:
    """Un joueur proche qui se déplace, un joueur loin, un juge de ligne immobile."""

    def update(self, frame_idx, image):
        from tennisvision.tracking.detector import Detection

        x = 600 + 5 * frame_idx
        return [
            Detection(frame_idx, 1, 0, "person", 0.9, x - 15, 520, x + 15, 600),
            Detection(
                frame_idx, 2, 0, "person", 0.8, 620 + 3 * frame_idx, 190, 640 + 3 * frame_idx, 238
            ),
            Detection(frame_idx, 3, 0, "person", 0.7, 1230, 150, 1250, 200),
        ]


class FausePose:
    def estimer(self, image, boites):
        sorties = []
        for x1, y1, x2, y2 in boites:
            kp = np.zeros((17, 3))
            kp[:, 2] = 0.9
            kp[15, :2] = (x1, y2)
            kp[16, :2] = (x2, y2)
            sorties.append(kp)
        return sorties


def test_pipeline_ecrit_court_et_players(tmp_path):
    import pandas as pd

    from tennisvision import pipeline

    chemin = _video_qui_bouge(tmp_path, n=15, bascule=99)
    sortie = tmp_path / "sortie"
    resume = pipeline.analyze(
        chemin,
        sortie,
        tracker=FauxTrackerJoueurs(),
        modele_balle="aucun",
        estimateur_pose=FausePose(),
    )
    assert resume["sorties"]["court"] == "court.json"
    assert resume["sorties"]["players"] == "players.csv"
    assert resume["court"]["n_segments"] == 1
    assert valider_fichier(sortie / "court.json") == []
    assert valider_fichier(sortie / "players.csv") == []
    joueurs = pd.read_csv(sortie / "players.csv")
    assert set(joueurs["player_id"]) == {"P1", "P2"}
    assert set(joueurs[joueurs["player_id"] == "P1"]["track_id"]) == {1}
    assert joueurs["kp15_c"].notna().all()
    assert resume["joueurs"]["n_frames_deux_joueurs"] == 15
    sans = pipeline.analyze(
        chemin,
        tmp_path / "s2",
        tracker=FauxTrackerJoueurs(),
        modele_balle="aucun",
        calibrer=False,
        write_video=False,
    )
    assert sans["sorties"]["players"] is None and sans["joueurs"] is None


class FauxBalle:
    modele_decrit: ClassVar[dict] = {"nom": "faux", "version": None, "sha256": None}
    pas_temporel = 1

    def pousser(self, idx, image):
        return []

    def terminer(self):
        return []


def test_masque_balle_impossible_ne_bloque_pas(tmp_path, monkeypatch):
    """Téléphone plus proche du fond que la marge du masque : la balle tourne sans masque."""
    from tennisvision import pipeline
    from tennisvision.balle.masque import MasqueCourt

    def refuser(*args, **kwargs):
        raise ValueError("un coin du court étendu passe derrière la caméra")

    monkeypatch.setattr(MasqueCourt, "depuis_court_json", refuser)
    chemin = _video_qui_bouge(tmp_path, n=8, bascule=99)
    resume = pipeline.analyze(
        chemin,
        tmp_path / "s",
        tracker=FauxTrackerJoueurs(),
        detecteur_balle=FauxBalle(),
        pose=False,
        write_video=False,
    )
    assert resume["sorties"]["players"] == "players.csv"
    assert resume["balle"]["masque"] is None
