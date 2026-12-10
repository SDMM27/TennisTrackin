"""Pose 2D (17 points clés COCO) des 2 joueurs retenus seulement, et pieds par les chevilles.

Le modèle (YOLO11 nano pose par défaut, registre `yolo11n_pose`) ne voit que deux recadrages
par frame, agrandis de `MARGE` autour de la boîte du joueur, et non l'image entière : c'est ce
qui garde le calcul bas. Dans chaque recadrage, la pose retenue est celle dont la boîte recouvre
le mieux celle du joueur.
"""

from collections.abc import Sequence

import numpy as np

MARGE = 0.2
TAILLE_ENTREE = 320
CHEVILLES = (15, 16)  # gauche, droite (COCO)
CONF_CHEVILLE = 0.5


def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class EstimateurPose:
    """Enveloppe d'un modèle YOLO pose (ultralytics)."""

    def __init__(self, modele: str | None = "yolo11n_pose", device: str | None = None) -> None:
        from ultralytics import YOLO  # import tardif : lourd

        from tennisvision.models import resoudre_modele

        self.chemin = resoudre_modele(modele)
        self.model = YOLO(str(self.chemin))
        self.device = device

    def estimer(
        self, image_bgr: np.ndarray, boites: Sequence[Sequence[float]]
    ) -> list[np.ndarray | None]:
        """Pour chaque boîte (x1, y1, x2, y2), un tableau 17×3 (x, y, confiance) ou None."""
        h_img, w_img = image_bgr.shape[:2]
        recadrages, origines, boites_locales = [], [], []
        for x1, y1, x2, y2 in boites:
            mx, my = MARGE * (x2 - x1), MARGE * (y2 - y1)
            xa, ya = int(max(0, x1 - mx)), int(max(0, y1 - my))
            xb, yb = int(min(w_img, x2 + mx)), int(min(h_img, y2 + my))
            recadrages.append(image_bgr[ya:yb, xa:xb])
            origines.append((xa, ya))
            boites_locales.append((x1 - xa, y1 - ya, x2 - xa, y2 - ya))
        sorties: list[np.ndarray | None] = [None] * len(boites)
        valides = [i for i, r in enumerate(recadrages) if r.shape[0] >= 8 and r.shape[1] >= 8]
        if not valides:
            return sorties
        resultats = self.model.predict(
            [recadrages[i] for i in valides],
            imgsz=TAILLE_ENTREE,
            device=self.device,
            verbose=False,
        )
        for i, res in zip(valides, resultats, strict=True):
            if res.keypoints is None or res.boxes is None or len(res.boxes) == 0:
                continue
            xyxy = res.boxes.xyxy.cpu().numpy()
            meilleur = max(range(len(xyxy)), key=lambda k: _iou(xyxy[k], boites_locales[i]))
            if _iou(xyxy[meilleur], boites_locales[i]) < 0.3:
                continue
            kp = res.keypoints.data[meilleur].cpu().numpy().astype(float)  # 17×3
            kp[:, 0] += origines[i][0]
            kp[:, 1] += origines[i][1]
            sorties[i] = kp
        return sorties


def pieds_par_chevilles(kp: np.ndarray | None) -> tuple[float, float] | None:
    """Milieu des chevilles si les deux sont assez sûres, sinon None."""
    if kp is None:
        return None
    gauche, droite = kp[CHEVILLES[0]], kp[CHEVILLES[1]]
    if gauche[2] < CONF_CHEVILLE or droite[2] < CONF_CHEVILLE:
        return None
    return float((gauche[0] + droite[0]) / 2), float((gauche[1] + droite[1]) / 2)
