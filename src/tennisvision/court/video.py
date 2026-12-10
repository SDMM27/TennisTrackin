"""Calibration d'une vidéo entière : image de fond, dérive du téléphone, repli manuel, court.json.

La caméra est fixe (trépied, grillage) : on calibre une **image de fond**, médiane de frames
échantillonnées sur l'intervalle, où les joueurs, qui bougent, disparaissent. Puis chaque frame
échantillonnée (tous les `pas_s` secondes) est contrôlée : ses pixels de ligne doivent coïncider
avec une calibration connue. Une suite d'au moins `n_derive` contrôles ratés (le téléphone a
bougé, ou la vue a changé) déclenche une nouvelle calibration sur le fond de ces frames ; un
contrôle raté isolé (joueur devant une ligne) est ignoré. Si aucune calibration ne tient, les
frames concernées n'ont pas de segment. La résolution temporelle des segments est donc le pas
d'échantillonnage.

Repli manuel : si la calibration automatique n'est pas fiable (`SEUIL_CONFIANCE`), les 4 coins
de `match.json` → `court_corners` sont utilisés (source `user`), affinés sur les lignes. Sans
coins, aucun `court.json` n'est écrit et le résultat dit qu'il faut les saisir.
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tennisvision.court.calibration import (
    SEUIL_CONFIANCE,
    Calibration,
    affiner,
    calibrer_coins,
    calibrer_image,
    confiance,
)
from tennisvision.court.lignes import masque_lignes
from tennisvision.io.video import iter_frames, lire_frames, probe, resolve_interval

logger = logging.getLogger(__name__)

PAS_S = 5.0
N_FOND_MAX = 40  # frames au plus dans une médiane de fond
N_DERIVE = 2  # contrôles ratés consécutifs avant recalibration
RATIO_CONTROLE = 0.6  # contrôle réussi si confiance(frame) >= ratio × confiance de référence
N_RECALIBRATIONS_MAX = 30
PAS_LECTURE_CONTINUE = 50  # pas (frames) sous lequel on décode en continu
N_ESSAIS_SEULES = 3  # frames calibrées seules quand le fond médian est flou


@dataclass
class ResultatCourt:
    """Calibrations retenues et leurs intervalles de frames (`fin` incluse, None = fin vidéo)."""

    image_size: tuple[int, int]
    segments: list[tuple[int, int | None, Calibration]] = field(default_factory=list)
    besoin_coins: bool = False
    n_controles: int = 0
    n_controles_ok: int = 0
    message: str | None = None

    def vers_court_json(self) -> dict:
        return {
            "schema_version": "1.0",
            "image_size": list(self.image_size),
            "segments": [
                {
                    "valid_from_frame": int(debut),
                    "valid_to_frame": None if fin is None else int(fin),
                    "homography": [[float(v) for v in ligne] for ligne in cal.homographie],
                    "keypoints_px": cal.keypoints_px(),
                    "reprojection_error_px": round(float(cal.erreur_reprojection_px), 3),
                    "confidence": round(float(cal.confiance), 4),
                    "source": cal.source,
                }
                for debut, fin, cal in self.segments
            ],
        }

    def resume(self) -> dict:
        return {
            "n_segments": len(self.segments),
            "sources": sorted({cal.source for _, _, cal in self.segments}),
            "confiance_min": min((cal.confiance for *_, cal in self.segments), default=None),
            "erreur_reprojection_px_max": max(
                (cal.erreur_reprojection_px for *_, cal in self.segments), default=None
            ),
            "pct_controles_ok": (
                round(100 * self.n_controles_ok / self.n_controles, 1) if self.n_controles else None
            ),
            "besoin_coins_manuels": self.besoin_coins,
            "message": self.message,
        }


def image_de_fond(images: list[np.ndarray]) -> np.ndarray:
    """Médiane pixel à pixel (les objets mobiles disparaissent)."""
    pile = np.stack(images[:N_FOND_MAX] if len(images) <= N_FOND_MAX else _repartir(images))
    return np.median(pile, axis=0).astype(np.uint8)


def _repartir(images: list[np.ndarray]) -> list[np.ndarray]:
    choix = np.linspace(0, len(images) - 1, N_FOND_MAX).round().astype(int)
    return [images[i] for i in choix]


def lire_court_corners(match_json: str | Path | None) -> dict | None:
    if match_json is None:
        return None
    with open(match_json, encoding="utf-8") as f:
        return json.load(f).get("court_corners")


def _calibrer_suite(images: list[np.ndarray]) -> Calibration | None:
    """Calibre une suite de frames : leur fond médian, puis, si la vue a bougé pendant la suite
    (fond flou), quelques frames prises seules. Retourne la première calibration fiable, sinon
    la meilleure trouvée."""
    meilleure = calibrer_image(image_de_fond(images))
    if meilleure is not None and meilleure.fiable:
        return meilleure
    for i in np.unique(np.linspace(0, len(images) - 1, min(N_ESSAIS_SEULES, len(images))).round()):
        cal = calibrer_image(images[int(i)])
        if cal is not None and cal.fiable:
            return cal
        if cal is not None and (meilleure is None or cal.confiance > meilleure.confiance):
            meilleure = cal
    return meilleure


def _calibrer_fond(images: list[np.ndarray], coins: dict | None) -> Calibration | None:
    """Automatique ; repli sur les coins manuels si elle n'est pas fiable."""
    auto = _calibrer_suite(images)
    if auto is not None and auto.fiable:
        return auto
    fond = image_de_fond(images)
    if coins is not None:
        hauteur, largeur = fond.shape[:2]
        return calibrer_coins(coins["px"], coins["kind"], fond, (largeur, hauteur))
    return auto


def calibrer_video(
    video: str | Path,
    start: int = 0,
    end: int | None = None,
    match_json: str | Path | None = None,
    pas_s: float = PAS_S,
    forcer_manuel: bool = False,
) -> ResultatCourt:
    """Calibre l'intervalle `[start, end]` d'une vidéo (voir l'en-tête du module)."""
    info = probe(video)
    start, end = resolve_interval(info, start, end)
    taille = (info.width, info.height)
    coins = lire_court_corners(match_json)
    if forcer_manuel and coins is None:
        raise ValueError("--manuel demande `court_corners` dans match.json")
    pas = max(1, round(pas_s * info.fps_nominal))
    resultat = ResultatCourt(image_size=taille)

    # Passe 1 : image de fond initiale sur au plus N_FOND_MAX frames réparties sur l'intervalle
    reparties = np.unique(np.linspace(start, end, N_FOND_MAX).round().astype(int))
    initiales = [f.image for f in lire_frames(info.path, reparties)]
    if not initiales:
        resultat.message = "aucune frame lisible"
        return resultat
    if forcer_manuel:
        principale = calibrer_coins(coins["px"], coins["kind"], image_de_fond(initiales), taille)
    else:
        principale = _calibrer_fond(initiales, coins)
    del initiales
    calibrations: list[Calibration] = []
    if principale is not None and (principale.fiable or principale.source == "user"):
        calibrations.append(principale)

    # Passe 2 : contrôle de chaque frame échantillonnée contre les calibrations connues ; seules
    # les frames d'une suite de contrôles ratés restent en mémoire (pour une recalibration).
    attribution: dict[int, int | None] = {}
    rates: list[tuple[int, np.ndarray, np.ndarray]] = []  # (idx, image, masque)
    recalibrations = 0
    derniere: list[int | None] = [None]

    def controler(masque: np.ndarray) -> int | None:
        meilleure, meilleure_conf = None, 0.0
        manuelle = None
        for k, cal in enumerate(calibrations):
            if cal.source == "user" and manuelle is None:
                manuelle = k
            c = confiance(cal.G, masque)
            if c >= max(RATIO_CONTROLE * cal.confiance, 0.3) and c > meilleure_conf:
                meilleure, meilleure_conf = k, c
        # Les coins manuels sont le repli quand les lignes sont peu détectables : ils valent pour
        # la frame même si le contrôle par les lignes échoue, faute de mieux.
        return meilleure if meilleure is not None else manuelle

    def suivre(masque: np.ndarray) -> int | None:
        """Petite dérive (téléphone qui glisse, panoramique) : réaffine la dernière calibration
        sur la frame ; nouvelle calibration si le résultat est fiable."""
        if derniere[0] is None or forcer_manuel:
            return None
        depart = calibrations[derniere[0]]
        g, erreur, n = affiner(depart.G, masque)
        c = confiance(g, masque)
        if c < SEUIL_CONFIANCE or n < 4:
            return None
        calibrations.append(
            Calibration(g, taille, c, erreur if np.isfinite(erreur) else 0.0, depart.source, n)
        )
        return len(calibrations) - 1

    def traiter_rates() -> None:
        nonlocal recalibrations
        if len(rates) >= N_DERIVE and recalibrations < N_RECALIBRATIONS_MAX and not forcer_manuel:
            recalibrations += 1
            cal = _calibrer_suite([image for _, image, _ in rates])
            if cal is not None and cal.fiable:
                calibrations.append(cal)
                for i, _, masque in rates:
                    attribution[i] = (
                        len(calibrations) - 1 if controler(masque) is not None else None
                    )
                rates.clear()
                return
        for i, _, _ in rates:
            attribution[i] = None
        rates.clear()

    indices = list(range(start, end + 1, pas))
    if indices[-1] != end and end - indices[-1] > pas // 2:
        indices.append(end)
    lecture = (
        iter_frames(info.path, start, end, step=pas)  # pas court : décodage continu
        if pas < PAS_LECTURE_CONTINUE
        else lire_frames(info.path, indices)
    )
    lus: list[int] = []
    for idx, _, image in lecture:
        lus.append(idx)
        masque = masque_lignes(image)
        k = controler(masque)
        if k is None:
            k = suivre(masque)
        resultat.n_controles += 1
        if k is None:
            rates.append((idx, image, masque))
            if len(rates) > N_FOND_MAX:  # garde une suite bornée (la plus récente)
                ancien = rates.pop(0)
                attribution[ancien[0]] = None
            continue
        derniere[0] = k
        if len(rates) < N_DERIVE:  # raté isolé : occultation, on garde la calibration
            for i, _, _ in rates:
                attribution[i] = k
            rates.clear()
        else:
            traiter_rates()
        attribution[idx] = k
    traiter_rates()
    indices = lus
    resultat.n_controles_ok = sum(1 for v in attribution.values() if v is not None)

    # Segments : suites de frames échantillonnées de même calibration, bornes à mi-chemin
    bornes = indices
    debut_seg, courant = None, None
    for n, idx in enumerate(bornes):
        k = attribution.get(idx)
        if k != courant:
            if courant is not None:
                fin = (bornes[n - 1] + idx) // 2
                resultat.segments.append((debut_seg, fin, calibrations[courant]))
            debut_seg = start if n == 0 else (bornes[n - 1] + idx) // 2 + 1
            courant = k
    if courant is not None:
        resultat.segments.append(
            (debut_seg, None if end == info.n_frames - 1 else end, calibrations[courant])
        )

    if not resultat.segments:
        resultat.besoin_coins = coins is None
        conf = principale.confiance if principale is not None else 0.0
        resultat.message = (
            f"calibration automatique non fiable (confiance {conf:.2f} < {SEUIL_CONFIANCE}) : "
            "placez les 4 coins du court dans match.json → court_corners"
            if coins is None
            else "aucune calibration ne correspond aux images, même avec les coins manuels"
        )
    return resultat


def ecrire_court_json(resultat: ResultatCourt, chemin: str | Path) -> Path | None:
    """Écrit `court.json` s'il y a au moins un segment ; sinon rien (retourne None)."""
    if not resultat.segments:
        return None
    chemin = Path(chemin)
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(resultat.vers_court_json(), f, indent=2)
    return chemin
