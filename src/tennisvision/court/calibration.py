"""Calibration image → court : appariement des lignes détectées au modèle ITF, puis affinage.

1. **Hypothèses** : chaque paire de droites « horizontales » détectées (de haut en bas) et chaque
   paire de « verticales » (de gauche à droite) donne 4 intersections ; on les associe à chaque
   paire de lignes du modèle de même famille (lignes de fond et de service ; lignes de double et
   de simple), ce qui fixe une homographie modèle → image par hypothèse.
2. **Score** : les lignes du modèle, échantillonnées tous les 20 cm, sont projetées dans
   l'image ; un point qui tombe sur un pixel de ligne compte +1, un point visible qui tombe à
   côté −0,5. Les hypothèses absurdes (court retourné, non convexe, ligne de fond proche plus
   courte que la lointaine alors que la caméra est derrière le fond de court) sont écartées.
3. **Affinage** des meilleures hypothèses : pour chaque ligne du modèle (ligne médiane
   comprise), les pixels de ligne dans une bande autour de sa projection donnent une droite
   image ajustée ; l'homographie est réestimée (moindres carrés robustes) pour que les points du
   modèle tombent sur ces droites, en resserrant la bande à chaque tour.

Convention du contrat : `homography` va de l'image (px) vers le court (m), origine au centre du
filet, `y` positif vers la caméra (docs/contracts.md). En interne, `G` va du court vers l'image.
"""

from dataclasses import dataclass, field
from itertools import combinations

import cv2
import numpy as np
from scipy.optimize import least_squares

from tennisvision.court.lignes import (
    Droite,
    ParamsLignes,
    detecter_droites,
    intersection,
    masque_lignes,
)
from tennisvision.schemas import COURT_KEYPOINTS_M, L, S, Wd, Ws

# Lignes du modèle ITF (extrémités en m)
LIGNES_M: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "fond_loin": ((-Wd, -L), (Wd, -L)),
    "service_loin": ((-Ws, -S), (Ws, -S)),
    "service_proche": ((-Ws, S), (Ws, S)),
    "fond_proche": ((-Wd, L), (Wd, L)),
    "double_gauche": ((-Wd, -L), (-Wd, L)),
    "simple_gauche": ((-Ws, -L), (-Ws, L)),
    "simple_droite": ((Ws, -L), (Ws, L)),
    "double_droite": ((Wd, -L), (Wd, L)),
    "mediane": ((0.0, -S), (0.0, S)),
}
# Familles utilisées pour les hypothèses (ordre image : haut → bas, gauche → droite)
HORIZONTALES_Y = (-L, -S, S, L)
VERTICALES_X = (-Wd, -Ws, Ws, Wd)
# Largeur du rectangle des coins manuels (match.json → court_corners.kind)
DEMI_LARGEUR = {"singles": Ws, "doubles": Wd}

PAS_ECHANTILLON_M = 0.2
SEUIL_CONFIANCE = 0.75  # en dessous : calibration automatique jugée non fiable (mesuré : vraies ≥ 0,9, fausses ≈ 0,56)
N_AFFINES = 6  # hypothèses affinées
HAUTEUR_COURT_MIN = 0.2  # part minimale de la hauteur d'image entre les deux fonds de court


def _echantillons() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points (N×3 homogènes) des lignes du modèle, indice de leur ligne, et voisins (N×3) à
    `PAS_ECHANTILLON_M` le long de la même ligne (pour mesurer la longueur image d'un pas)."""
    points, indices, voisins = [], [], []
    for k, ((x1, y1), (x2, y2)) in enumerate(LIGNES_M.values()):
        longueur = np.hypot(x2 - x1, y2 - y1)
        n = max(2, int(longueur / PAS_ECHANTILLON_M) + 1)
        t = np.linspace(0, 1, n)
        ux, uy = (x2 - x1) / longueur, (y2 - y1) / longueur
        xs, ys = x1 + t * (x2 - x1), y1 + t * (y2 - y1)
        points.append(np.column_stack([xs, ys, np.ones(n)]))
        voisins.append(
            np.column_stack([xs + ux * PAS_ECHANTILLON_M, ys + uy * PAS_ECHANTILLON_M, np.ones(n)])
        )
        indices.append(np.full(n, k))
    return np.vstack(points), np.concatenate(indices), np.vstack(voisins)


POINTS_M, LIGNE_DU_POINT, VOISINS_M = _echantillons()
NOMS_LIGNES = tuple(LIGNES_M)


@dataclass
class Calibration:
    """Résultat d'une calibration. `G` : court (m) → image (px) ; `homographie` : l'inverse."""

    G: np.ndarray
    image_size: tuple[int, int]
    confiance: float
    erreur_reprojection_px: float
    source: str = "auto"
    n_droites: int = 0
    details: dict = field(default_factory=dict)

    @property
    def homographie(self) -> np.ndarray:
        h = np.linalg.inv(self.G)
        return h / h[2, 2]

    def projeter_image(self, points_m) -> np.ndarray:
        """Court (m) → image (px), N×2."""
        return _projeter(self.G, np.asarray(points_m, dtype=float))

    def projeter_court(self, points_px) -> np.ndarray:
        """Image (px) → court (m), N×2."""
        return _projeter(self.homographie, np.asarray(points_px, dtype=float))

    def keypoints_px(self) -> list[list[float] | None]:
        """Les 14 points clés en px, `None` hors de l'image."""
        largeur, hauteur = self.image_size
        sortie: list[list[float] | None] = []
        for x, y in self.projeter_image(COURT_KEYPOINTS_M):
            dedans = np.isfinite(x) and np.isfinite(y) and 0 <= x < largeur and 0 <= y < hauteur
            sortie.append([round(float(x), 2), round(float(y), 2)] if dedans else None)
        return sortie

    @property
    def fiable(self) -> bool:
        return self.confiance >= SEUIL_CONFIANCE


def _projeter(matrice: np.ndarray, points: np.ndarray) -> np.ndarray:
    homogenes = np.column_stack([points[:, :2], np.ones(len(points))]) @ np.asarray(matrice).T
    w = homogenes[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        sortie = homogenes[:, :2] / w[:, None]
    sortie[np.abs(w) < 1e-12] = np.nan
    return sortie


def _projeter_lot(gs: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Projette les points (N×3) par un lot d'homographies (K×3×3) : x, y (K×N), w > 0."""
    p = np.einsum("kij,nj->kni", gs, points)
    w = p[:, :, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = p[:, :, 0] / w
        y = p[:, :, 1] / w
    return x, y, w > 1e-9


def _scores(gs: np.ndarray, masque_dilate: np.ndarray) -> np.ndarray:
    """Longueur (px) de lignes du modèle projetées sur des pixels de ligne, moins la moitié de
    la longueur visible qui tombe à côté. Pondérer par la longueur image d'un pas défavorise un
    court écrasé sur une zone pleine de pixels clairs (filet, panneaux)."""
    hauteur, largeur = masque_dilate.shape
    scores = np.empty(len(gs))
    for debut in range(0, len(gs), 512):
        lot = gs[debut : debut + 512]
        x, y, devant = _projeter_lot(lot, POINTS_M)
        xv, yv, _ = _projeter_lot(lot, VOISINS_M)
        with np.errstate(invalid="ignore"):
            pas = np.clip(np.hypot(xv - x, yv - y), 0, 0.05 * hauteur)
        dedans = devant & (x >= 0) & (x < largeur) & (y >= 0) & (y < hauteur)
        pas = np.where(dedans, pas, 0.0)
        xi = np.where(dedans, x, 0).astype(int)
        yi = np.where(dedans, y, 0).astype(int)
        touche = dedans & (masque_dilate[yi, xi] > 0)
        scores[debut : debut + 512] = (pas * touche).sum(1) - 0.5 * (pas * (dedans & ~touche)).sum(
            1
        )
    return scores


def _plausible(g: np.ndarray, largeur: int, hauteur: int) -> bool:
    """Court à l'endroit, convexe, vu de derrière le fond proche, pas démesuré."""
    coins = _projeter(g, np.array([[-Wd, -L], [Wd, -L], [Wd, L], [-Wd, L]]))
    if not np.all(np.isfinite(coins)):
        return False
    # Tous les coins devant la caméra (w > 0)
    w = (np.column_stack([[-Wd, Wd, Wd, -Wd], [-L, -L, L, L], np.ones(4)]) @ g.T)[:, 2]
    if np.any(w <= 0):
        return False
    lg, ld, pd, pg = coins
    if not (lg[0] < ld[0] and pg[0] < pd[0] and lg[1] < pg[1] and ld[1] < pd[1]):
        return False
    if np.linalg.norm(pd - pg) < np.linalg.norm(ld - lg):  # fond proche plus court : non
        return False
    if not cv2.isContourConvex(coins.astype(np.float32).reshape(-1, 1, 2)):
        return False
    # Court écrasé (homographie quasi dégénérée) : surface et côtés minimaux
    if cv2.contourArea(coins.astype(np.float32)) < 0.03 * largeur * hauteur:
        return False
    if np.linalg.norm(ld - lg) < 0.05 * hauteur:
        return False
    # Vu de derrière le fond de court, le court occupe une bonne part de la hauteur d'image ; un
    # court « écrasé » sur le maillage blanc du filet (piège mesuré sur TenniSet) n'en couvre
    # qu'environ 10 %.
    if min(pg[1] - lg[1], pd[1] - ld[1]) < HAUTEUR_COURT_MIN * hauteur:
        return False
    marge = 2.0
    return bool(
        np.all(coins[:, 0] > -marge * largeur)
        and np.all(coins[:, 0] < (1 + marge) * largeur)
        and np.all(coins[:, 1] > -marge * hauteur)
        and np.all(coins[:, 1] < (1 + marge) * hauteur)
        and lg[1] < hauteur  # le fond loin est au-dessus du bas de l'image
    )


def _hypotheses(
    horizontales: list[Droite], verticales: list[Droite], largeur: int, hauteur: int
) -> np.ndarray:
    gs = []
    for h1, h2 in combinations(horizontales, 2):
        for v1, v2 in combinations(verticales, 2):
            image = [
                intersection(h1, v1),
                intersection(h1, v2),
                intersection(h2, v2),
                intersection(h2, v1),
            ]
            if any(p is None for p in image):
                continue
            image = np.array(image, dtype=np.float32)
            if np.any(np.abs(image) > 4 * max(largeur, hauteur)):
                continue
            for ya, yb in combinations(HORIZONTALES_Y, 2):
                for xa, xb in combinations(VERTICALES_X, 2):
                    court = np.array([[xa, ya], [xb, ya], [xb, yb], [xa, yb]], dtype=np.float32)
                    g = cv2.getPerspectiveTransform(court, image)
                    if _plausible(g, largeur, hauteur):
                        gs.append(g)
    return np.array(gs).reshape(-1, 3, 3)


def _droites_observees(g: np.ndarray, masque: np.ndarray, rayon: float) -> dict[int, np.ndarray]:
    """Pour chaque ligne du modèle, droite image (a, b, c) ajustée sur les pixels de sa bande."""
    hauteur, largeur = masque.shape
    min_pixels = max(15, int(0.03 * hauteur))
    sortie: dict[int, np.ndarray] = {}
    xs, ys = _projeter(g, POINTS_M).T
    for k in range(len(NOMS_LIGNES)):
        sel = (LIGNE_DU_POINT == k) & np.isfinite(xs)
        if sel.sum() < 2:
            continue
        bande = np.zeros_like(masque)
        pts = np.column_stack([xs[sel], ys[sel]])
        pts = np.clip(pts, -10 * largeur, 10 * largeur).round().astype(np.int32)
        cv2.polylines(bande, [pts.reshape(-1, 1, 2)], False, 255, int(2 * rayon + 1))
        yy, xx = np.nonzero(bande & masque)
        if len(xx) < min_pixels:
            continue
        vx, vy, x0, y0 = cv2.fitLine(
            np.column_stack([xx, yy]).astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01
        ).ravel()
        a, b = float(vy), float(-vx)
        sortie[k] = np.array([a, b, -(a * float(x0) + b * float(y0))])
    return sortie


def _residus(params: np.ndarray, droites: dict[int, np.ndarray], points: dict[int, np.ndarray]):
    g = np.append(params, 1.0).reshape(3, 3)
    sortie = []
    for k, droite in droites.items():
        p = points[k] @ g.T
        sortie.append((p[:, :2] / p[:, 2:3]) @ droite[:2] + droite[2])
    return np.concatenate(sortie)


def affiner(
    g: np.ndarray, masque: np.ndarray, rayons_relatifs=(0.012, 0.007, 0.004)
) -> tuple[np.ndarray, float, int]:
    """Affine `g` sur le masque : (g affinée, erreur moyenne aux droites en px, n droites)."""
    hauteur = masque.shape[0]
    g = g / g[2, 2]
    erreur, n = np.inf, 0
    for rayon_rel in rayons_relatifs:
        rayon = max(2.0, rayon_rel * hauteur)
        droites = _droites_observees(g, masque, rayon)
        familles_h = sum(1 for k in droites if k < 4)
        if len(droites) < 4 or familles_h < 2 or len(droites) - familles_h < 2:
            break
        points = {k: POINTS_M[LIGNE_DU_POINT == k] for k in droites}
        res = least_squares(
            _residus, g.ravel()[:8], args=(droites, points), loss="soft_l1", f_scale=2.0
        )
        candidat = np.append(res.x, 1.0).reshape(3, 3)
        if not _plausible(candidat, masque.shape[1], hauteur):
            break
        g = candidat
        residus = np.abs(_residus(res.x, droites, points))
        # Seuls les points visibles comptent dans l'erreur affichée
        erreur, n = float(np.median(residus)), len(droites)
    return g, erreur, n


def confiance(g: np.ndarray, masque: np.ndarray) -> float:
    """Part des points visibles des lignes du modèle qui tombent sur un pixel de ligne."""
    hauteur, largeur = masque.shape
    dilate = cv2.dilate(masque, np.ones((3, 3), np.uint8))
    x, y = _projeter(g, POINTS_M).T
    dedans = np.isfinite(x) & (x >= 0) & (x < largeur) & (y >= 0) & (y < hauteur)
    if dedans.sum() < 50:  # trop peu du court est visible pour juger
        return 0.0
    touche = dilate[y[dedans].astype(int), x[dedans].astype(int)] > 0
    return float(touche.mean())


def calibrer_image(
    image_bgr: np.ndarray, params: ParamsLignes | None = None, masque: np.ndarray | None = None
) -> Calibration | None:
    """Calibration automatique d'une image (idéalement une image de fond sans joueurs).

    Retourne `None` si aucune hypothèse plausible n'existe (pas assez de lignes).
    """
    hauteur, largeur = image_bgr.shape[:2]
    if masque is None:
        masque = masque_lignes(image_bgr, params)
    horizontales, verticales = detecter_droites(masque, params)
    gs = _hypotheses(horizontales, verticales, largeur, hauteur)
    if len(gs) == 0:
        return None
    dilate = cv2.dilate(masque, np.ones((5, 5), np.uint8))
    scores = _scores(gs, dilate)
    meilleures = np.argsort(-scores)[:N_AFFINES]
    retenue: Calibration | None = None
    meilleur_score = -np.inf
    for i in meilleures:
        g, erreur, n = affiner(gs[i], masque)
        score = float(_scores(g[None], dilate)[0])
        if score > meilleur_score:
            meilleur_score = score
            retenue = Calibration(
                G=g,
                image_size=(largeur, hauteur),
                confiance=confiance(g, masque),
                erreur_reprojection_px=erreur if np.isfinite(erreur) else 0.0,
                n_droites=n,
                details={
                    "n_horizontales": len(horizontales),
                    "n_verticales": len(verticales),
                    "n_hypotheses": len(gs),
                },
            )
    return retenue


def calibrer_coins(
    coins_px, type_rectangle: str, image_bgr: np.ndarray | None, image_size: tuple[int, int]
) -> Calibration:
    """Repli manuel : 4 coins (loin-gauche, loin-droite, près-droite, près-gauche) du rectangle
    de simple ou de double (`match.json` → `court_corners`), affinés sur l'image si elle est
    donnée et si l'affinage ne dégrade pas l'accord avec les lignes."""
    demi = DEMI_LARGEUR[type_rectangle]
    court = np.array([[-demi, -L], [demi, -L], [demi, L], [-demi, L]], dtype=np.float32)
    g = cv2.getPerspectiveTransform(court, np.asarray(coins_px, dtype=np.float32))
    g = g / g[2, 2]
    if image_bgr is None:
        return Calibration(g, image_size, confiance=1.0, erreur_reprojection_px=0.0, source="user")
    masque = masque_lignes(image_bgr)
    conf_brute = confiance(g, masque)
    g_aff, erreur, n = affiner(g, masque)
    conf_aff = confiance(g_aff, masque)
    if conf_aff >= conf_brute:
        return Calibration(
            g_aff, image_size, conf_aff, erreur if np.isfinite(erreur) else 0.0, "user", n
        )
    return Calibration(g, image_size, conf_brute, 0.0, "user", 0)
