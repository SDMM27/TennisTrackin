"""Commande de comparaison 30 / 60 fps (décimation sans réencodage)."""

import json
from typing import ClassVar

import numpy as np
import pandas as pd

from tennisvision.balle import cadence
from tennisvision.balle.detecteur import Candidat


class FauxDetecteur:
    """Balle en x = 10 + idx, y = 20 ; enregistre le fps reçu."""

    instances: ClassVar[list] = []

    def __init__(self, modele, device=None, seuil_score=0.5, fps=None, architecture=None):
        self.fps = fps
        self.indices = []
        FauxDetecteur.instances.append(self)

    def pousser(self, idx, image):
        self.indices.append(idx)
        return [Candidat(idx, 10.0 + idx, 20.0, 0.9)]

    def terminer(self):
        return []


def test_comparer_cadences(tmp_path, video_vfr, monkeypatch):
    monkeypatch.setattr(cadence, "DetecteurBalle", FauxDetecteur)
    FauxDetecteur.instances = []
    n = 12
    gt = pd.DataFrame(
        {
            "frame_idx": range(n),
            "t_ms": np.arange(n) * 33.0,
            "x": 10.0 + np.arange(n),
            "y": 20.0,
            "visible": 1,
            "score": np.nan,
            "source": "annotation",
        }
    )
    chemin_gt = tmp_path / "ball.csv"
    gt.to_csv(chemin_gt, index=False)
    resultat = cadence.comparer_cadences(video_vfr, chemin_gt, dossier_sortie=tmp_path / "o")
    pleine, decimee = FauxDetecteur.instances
    assert decimee.indices == [i for i in pleine.indices if i % 2 == 0]
    assert decimee.fps == pleine.fps / 2
    assert resultat["n_frames_gt_paires"] == 6
    assert set(resultat) >= {"60fps_toutes", "60fps_paires", "30fps_paires", "avertissement"}
    doc = json.loads((tmp_path / "o" / "cadence.json").read_text(encoding="utf-8"))
    assert doc["n_frames_gt"] == n
