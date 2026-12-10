"""Lot 5 : vérité terrain du court sur TenniSet et prédictions à comparer (banc `eval`).

Vérité **semi-automatique**, faute de jeu amateur annoté : pour chaque vidéo, une frame de jeu ;
chaque point clé est placé grossièrement à la position prédite (contrôlée visuellement sur
l'image de contrôle écrite à côté : bonne intersection ou non), puis **accroché localement** :
dans une fenêtre de ±14 px autour du point, les deux lignes du court qui s'y croisent sont
ajustées sur les pixels clairs **de la frame elle-même** (Hough puis moindres carrés) et le point
est leur intersection. Un point est laissé nul si les deux lignes ne sont pas trouvées (joueur
devant, hors image) ou si la fenêtre est **ambiguë** : une troisième ligne y passe (bande du
filet parallèle à la ligne de service lointaine, par exemple), ou l'intersection est à plus de
6 px du placement grossier. L'accrochage ne dépend ni de l'homographie globale ni du modèle
ITF, qui sont ce qu'on évalue ; il hérite du placement grossier le choix de l'intersection,
d'où le contrôle visuel.

Prédiction : `calibrer_video` sur l'intervalle du point TenniSet qui contient la frame (image de
fond de ce point, sans la frame annotée elle-même).

Usage : python scripts/lot5_verite_court.py <dossier_sortie>
Écrit <sortie>/verite/<V>/court.json, <sortie>/verite/splits.json, <sortie>/predictions/<V>/
court.json et <sortie>/controle_<V>.jpg.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from tennisvision.court.lignes import masque_lignes
from tennisvision.court.video import calibrer_video, ecrire_court_json
from tennisvision.datasets.tenniset import load_points
from tennisvision.io.video import lire_frames, probe
from tennisvision.schemas import COURT_KEYPOINTS_M

DEMI_FENETRE = 14
# Frame annotée par vidéo : milieu du 4e point de la liste TenniSet (même choix que l'essai)
VIDEOS = ("V006", "V007", "V008", "V010")


def _droites_locales(fenetre: np.ndarray) -> list[tuple[float, float, float]]:
    """Jusqu'à 2 droites (a, b, c) d'angles distincts, ajustées sur les pixels de la fenêtre."""
    yy, xx = np.nonzero(fenetre)
    if len(xx) < 10:
        return []
    restants = np.column_stack([xx, yy]).astype(np.float32)
    droites: list[tuple[float, float, float]] = []
    angles: list[float] = []
    lignes = cv2.HoughLines(fenetre, 1, np.pi / 180, 8)
    if lignes is None:
        return []
    explique = np.zeros(len(restants), dtype=bool)
    for rho, theta in np.asarray(lignes).reshape(-1, 2):
        if any(min(abs(theta - a), np.pi - abs(theta - a)) < np.radians(15) for a in angles):
            continue
        a, b = np.cos(theta), np.sin(theta)
        d = np.abs(restants @ np.array([a, b]) - rho)
        proches = restants[d <= 2.5]
        if len(proches) < 6:
            continue
        explique |= d <= 3.5
        vx, vy, x0, y0 = cv2.fitLine(proches, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        aa, bb = float(vy), float(-vx)
        droites.append((aa, bb, -(aa * float(x0) + bb * float(y0))))
        angles.append(theta)
        if len(droites) == 2:
            break
    if len(droites) == 2 and (~explique).mean() > 0.15:  # une autre ligne passe : ambigu
        return []
    return droites


def accrocher(masque: np.ndarray, point) -> list[float] | None:
    hauteur, largeur = masque.shape
    x, y = round(point[0]), round(point[1])
    x0, y0 = x - DEMI_FENETRE, y - DEMI_FENETRE
    if x0 < 0 or y0 < 0 or x + DEMI_FENETRE >= largeur or y + DEMI_FENETRE >= hauteur:
        return None
    droites = _droites_locales(masque[y0 : y + DEMI_FENETRE + 1, x0 : x + DEMI_FENETRE + 1])
    if len(droites) < 2:
        return None
    px, py, w = np.cross(droites[0], droites[1])
    if abs(w) < 1e-9:
        return None
    px, py = px / w + x0, py / w + y0
    if abs(px - point[0]) > 6 or abs(py - point[1]) > 6:
        return None
    return [round(float(px), 2), round(float(py), 2)]


def main(sortie: Path) -> None:
    points = load_points("data/annotations/points.txt")
    splits = {"train": [], "val": [], "test": list(VIDEOS)}
    (sortie / "verite").mkdir(parents=True, exist_ok=True)
    resume = {}
    for nom in VIDEOS:
        video = Path(f"data/videos/{nom}.mp4")
        annot = json.loads(Path(f"data/annotations/{nom}.json").read_text(encoding="utf-8"))
        pt = annot["classes"]["Point"][3]
        frame = int((pt["start"] + pt["end"]) // 2)
        info = probe(video)
        image = next(lire_frames(video, [frame])).image
        masque = masque_lignes(image)
        ligne = points[
            (points["video"] == nom) & (points["start"] <= frame) & (points["end"] >= frame)
        ]
        debut, fin = int(ligne["start"].iloc[0]), int(ligne["end"].iloc[0])
        pred = calibrer_video(video, debut, fin)
        valides_a = [c for d, f, c in pred.segments if d <= frame and (f is None or frame <= f)]
        if not valides_a:
            print(f"{nom} : pas de calibration prédite à la frame {frame}", file=sys.stderr)
            continue
        grossier = valides_a[0].keypoints_px()  # contrôlé sur l'image de contrôle
        verite = [accrocher(masque, p) if p is not None else None for p in grossier]
        valides = [k for k, p in enumerate(verite) if p is not None]
        if len(valides) < 4:
            print(f"{nom} : {len(valides)} points accrochés, vidéo écartée", file=sys.stderr)
            continue
        src = np.array([verite[k] for k in valides], dtype=np.float32)
        dst = np.array([COURT_KEYPOINTS_M[k] for k in valides], dtype=np.float32)
        h, _ = cv2.findHomography(src, dst, 0)
        doc = {
            "schema_version": "1.0",
            "image_size": [info.width, info.height],
            "segments": [
                {
                    "valid_from_frame": frame,
                    "valid_to_frame": frame,
                    "homography": h.tolist(),
                    "keypoints_px": verite,
                    "reprojection_error_px": 0.0,
                    "source": "annotation",
                }
            ],
        }
        (sortie / "verite" / nom).mkdir(exist_ok=True)
        with open(sortie / "verite" / nom / "court.json", "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2)
        (sortie / "predictions" / nom).mkdir(parents=True, exist_ok=True)
        ecrire_court_json(pred, sortie / "predictions" / nom / "court.json")
        controle = image.copy()
        for k, p in enumerate(verite):
            if p is not None:
                cv2.circle(controle, (int(p[0]), int(p[1])), 6, (0, 0, 255), 1)
                cv2.putText(
                    controle,
                    str(k),
                    (int(p[0]) + 7, int(p[1]) - 7),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    1,
                )
        cv2.imwrite(str(sortie / f"controle_{nom}.jpg"), controle, [cv2.IMWRITE_JPEG_QUALITY, 80])
        resume[nom] = {
            "frame": frame,
            "point": [debut, fin],
            "n_points_verite": len(valides),
            "prediction": pred.resume(),
        }
    with open(sortie / "verite" / "splits.json", "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    print(json.dumps(resume, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
