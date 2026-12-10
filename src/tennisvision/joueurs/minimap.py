"""Minimap vue de dessus du court, incrustée dans la vidéo annotée (positions des joueurs).

La balle n'y figure pas : sa projection au sol n'est valable qu'au rebond (ADR-006).
"""

from collections.abc import Mapping

import cv2
import numpy as np

from tennisvision.court.calibration import LIGNES_M
from tennisvision.schemas import L, Wd

MARGE_M = 3.0
COULEURS = {"P1": (60, 200, 255), "P2": (255, 120, 60)}  # BGR


def _vers_carte(x: float, y: float, echelle: float) -> tuple[int, int]:
    return round((x + Wd + MARGE_M) * echelle), round((y + L + MARGE_M) * echelle)


def dessiner_minimap(
    image: np.ndarray,
    positions: Mapping[str, tuple[float, float]],
    hauteur_relative: float = 0.32,
) -> np.ndarray:
    """Incruste la minimap en haut à droite (modifie et retourne `image`).

    `positions` : `player_id` -> (x, y) au sol en mètres.
    """
    h_img, w_img = image.shape[:2]
    hauteur = int(h_img * hauteur_relative)
    echelle = hauteur / (2 * (L + MARGE_M))
    largeur = round(2 * (Wd + MARGE_M) * echelle)
    carte = np.full((hauteur, largeur, 3), (70, 110, 60), np.uint8)
    for (x1, y1), (x2, y2) in LIGNES_M.values():
        cv2.line(
            carte, _vers_carte(x1, y1, echelle), _vers_carte(x2, y2, echelle), (255, 255, 255), 1
        )
    cv2.line(
        carte,
        _vers_carte(-Wd - 0.9, 0, echelle),
        _vers_carte(Wd + 0.9, 0, echelle),
        (200, 200, 200),
        1,
    )
    rayon = max(3, hauteur // 40)
    for pid, (x, y) in positions.items():
        if np.isfinite(x) and np.isfinite(y):
            cv2.circle(carte, _vers_carte(x, y, echelle), rayon, COULEURS.get(pid, (0, 0, 255)), -1)
    x0, y0 = w_img - largeur - 10, 10
    if x0 < 0 or y0 + hauteur > h_img:
        return image
    zone = image[y0 : y0 + hauteur, x0 : x0 + largeur]
    image[y0 : y0 + hauteur, x0 : x0 + largeur] = cv2.addWeighted(zone, 0.25, carte, 0.75, 0)
    return image
