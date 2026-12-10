"""Lignes du court dans l'image : masque des pixels de ligne blanche, puis droites (Hough).

Une ligne de court est fine, claire et peu saturée sur un fond plus sombre. Le masque garde les
pixels nettement plus clairs que leur voisinage (chapeau haut-de-forme morphologique, plus
large que la ligne mais plus étroit que les bandes de tonte ou les ombres) et peu saturés. Les
segments de Hough probabiliste sont ensuite regroupés en droites (même angle, même distance à
l'origine), chacune réajustée sur ses pixels.

Toutes les tailles sont relatives à la hauteur de l'image (la même chaîne sert en 720p et 1080p).
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ParamsLignes:
    """Réglages de la détection, en fraction de la hauteur d'image sauf mention contraire."""

    noyau_chapeau: float = 0.014  # côté du noyau du chapeau haut-de-forme
    seuil_chapeau: int = 18  # écart de luminance minimal (0-255) avec le voisinage
    saturation_max: int = 110  # 0-255 : au-delà, le pixel est coloré, pas blanc
    longueur_min: float = 0.06  # longueur minimale d'un segment de Hough
    trou_max: float = 0.012  # trou maximal à l'intérieur d'un segment
    seuil_hough: int = 40  # votes minimaux
    tolerance_angle_deg: float = 1.5  # regroupement : écart d'angle
    tolerance_distance: float = 0.006  # regroupement : écart de distance à l'origine
    angle_horizontal_deg: float = 25.0  # |angle| sous ce seuil : ligne « horizontale »
    n_max_par_famille: int = 9  # droites gardées par famille (horizontales, verticales)
    aire_min_px: int = 6  # amas de pixels clairs plus petits : bruit
    ecart_min: float = 0.02  # écart minimal entre deux droites d'une même famille


@dataclass(frozen=True)
class Droite:
    """Droite image `a·x + b·y + c = 0` (a² + b² = 1), avec le poids (pixels) qui la soutient."""

    a: float
    b: float
    c: float
    poids: float

    @property
    def homogene(self) -> np.ndarray:
        return np.array([self.a, self.b, self.c])

    @property
    def angle_deg(self) -> float:
        """Angle de la direction de la droite avec l'horizontale, dans [-90, 90[."""
        angle = np.degrees(np.arctan2(self.a, -self.b))  # direction = (-b, a)
        return float((angle + 90) % 180 - 90)

    def y_en(self, x: float) -> float:
        return -(self.a * x + self.c) / self.b if abs(self.b) > 1e-9 else np.inf

    def x_en(self, y: float) -> float:
        return -(self.b * y + self.c) / self.a if abs(self.a) > 1e-9 else np.inf


def masque_lignes(image_bgr: np.ndarray, params: ParamsLignes | None = None) -> np.ndarray:
    """Masque binaire (uint8 0/255) des pixels de ligne blanche."""
    p = params or ParamsLignes()
    hauteur = image_bgr.shape[0]
    gris = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    cote = max(5, round(hauteur * p.noyau_chapeau) | 1)
    noyau = cv2.getStructuringElement(cv2.MORPH_RECT, (cote, cote))
    chapeau = cv2.morphologyEx(gris, cv2.MORPH_TOPHAT, noyau)
    saturation = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)[:, :, 1]
    masque = ((chapeau >= p.seuil_chapeau) & (saturation <= p.saturation_max)).astype(np.uint8)
    # Retire les petits amas isolés (bruit de compression, texte fin) sans déplacer ni amincir
    # les lignes : une ouverture morphologique décale d'un pixel (noyau pair) ou efface les
    # lignes lointaines de 2 px (noyau 3×3).
    _, etiquettes, stats, _ = cv2.connectedComponentsWithStats(masque, connectivity=8)
    garder = stats[:, cv2.CC_STAT_AREA] >= p.aire_min_px
    garder[0] = False
    masque = garder[etiquettes].astype(np.uint8)
    return masque * 255


def _droite_par_points(points: np.ndarray, poids: float) -> Droite:
    vx, vy, x0, y0 = cv2.fitLine(points.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    a, b = float(vy), float(-vx)
    return Droite(a, b, -(a * float(x0) + b * float(y0)), poids)


def droite_par_deux_points(p1, p2, poids: float = 1.0) -> Droite:
    (x1, y1), (x2, y2) = p1, p2
    a, b = y2 - y1, x1 - x2
    norme = float(np.hypot(a, b)) or 1.0
    a, b = a / norme, b / norme
    return Droite(float(a), float(b), float(-(a * x1 + b * y1)), poids)


def detecter_droites(
    masque: np.ndarray, params: ParamsLignes | None = None
) -> tuple[list[Droite], list[Droite]]:
    """(horizontales triées de haut en bas, verticales triées de gauche à droite).

    « Horizontale » : angle avec l'horizontale sous `angle_horizontal_deg` (lignes de fond et
    de service vues de derrière le fond de court) ; les autres sont les lignes latérales et la
    ligne médiane, qui convergent vers le point de fuite.
    """
    p = params or ParamsLignes()
    hauteur, largeur = masque.shape[:2]
    segments = cv2.HoughLinesP(
        masque,
        1,
        np.pi / 360,
        p.seuil_hough,
        minLineLength=max(10, int(hauteur * p.longueur_min)),
        maxLineGap=max(2, int(hauteur * p.trou_max)),
    )
    if segments is None:
        return [], []
    groupes: list[dict] = []
    tol_rho = hauteur * p.tolerance_distance
    for x1, y1, x2, y2 in np.asarray(segments).reshape(-1, 4).astype(float):
        d = droite_par_deux_points((x1, y1), (x2, y2))
        theta, rho = _normale(d)
        longueur = float(np.hypot(x2 - x1, y2 - y1))
        for g in groupes:
            dtheta = abs(theta - g["theta"])
            dtheta = min(dtheta, 180 - dtheta)
            meme_sens = abs(theta - g["theta"]) <= 90
            drho = abs(rho - g["rho"]) if meme_sens else abs(rho + g["rho"])
            if dtheta <= p.tolerance_angle_deg and drho <= tol_rho:
                g["points"].extend([(x1, y1), (x2, y2)])
                g["poids"] += longueur
                break
        else:
            groupes.append(
                {"theta": theta, "rho": rho, "points": [(x1, y1), (x2, y2)], "poids": longueur}
            )
    droites = [_droite_par_points(np.array(g["points"]), g["poids"]) for g in groupes]
    horizontales = [d for d in droites if abs(d.angle_deg) < p.angle_horizontal_deg]
    verticales = [d for d in droites if abs(d.angle_deg) >= p.angle_horizontal_deg]
    # Suppression des non-maxima : le maillage du filet donne des droites serrées et parallèles
    # qui évinceraient les vraies lignes du top ; on écarte une droite trop proche (mesurée au
    # centre de l'image) d'une droite plus forte de la même famille.
    ecart = p.ecart_min * hauteur
    horizontales = _non_maxima(horizontales, lambda d: d.y_en(largeur / 2), ecart, p)
    verticales = _non_maxima(verticales, lambda d: d.x_en(hauteur / 2), ecart, p)
    horizontales.sort(key=lambda d: d.y_en(largeur / 2))
    verticales.sort(key=lambda d: d.x_en(hauteur / 2))
    return horizontales, verticales


def _non_maxima(droites: list[Droite], position, ecart: float, p: ParamsLignes) -> list[Droite]:
    gardees: list[Droite] = []
    for d in sorted(droites, key=lambda d: -d.poids):
        if all(abs(position(d) - position(g)) > ecart for g in gardees):
            gardees.append(d)
        if len(gardees) == p.n_max_par_famille:
            break
    return gardees


def _normale(d: Droite) -> tuple[float, float]:
    """(theta en degrés dans [0, 180[, rho) de la forme normale x·cos θ + y·sin θ = rho."""
    theta = float(np.degrees(np.arctan2(d.b, d.a)))
    rho = -d.c
    if theta < 0:
        theta += 180
        rho = -rho
    if theta >= 180:
        theta -= 180
        rho = -rho
    return theta, rho


def intersection(d1: Droite, d2: Droite) -> tuple[float, float] | None:
    x, y, w = np.cross(d1.homogene, d2.homogene)
    if abs(w) < 1e-9:
        return None
    return float(x / w), float(y / w)
