"""Pipeline d'analyse : ingestion -> personnes + balle -> exports et vidéo annotée."""

import json
import logging
import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import cv2

from tennisvision import __version__, config
from tennisvision.balle.detecteur import Candidat, DetecteurBalle
from tennisvision.balle.masque import MasqueCourt
from tennisvision.balle.trajectoire import (
    ParamsTrajectoire,
    construire_ball_csv_diagnostic,
    ecrire_ball_csv,
)
from tennisvision.config import DEFAULT_CONF, DEFAULT_IMGSZ
from tennisvision.court.video import calibrer_video, ecrire_court_json
from tennisvision.io.video import (
    VideoWriter,
    frame_index,
    iter_frames,
    probe,
    resolve_interval,
    write_frames_parquet,
)
from tennisvision.joueurs import appliquer_pose, construire_players, ecrire_players_csv
from tennisvision.joueurs.identite import changements_de_cote, histogramme_torse
from tennisvision.joueurs.minimap import COULEURS, dessiner_minimap
from tennisvision.joueurs.selection import (
    dans_court_etendu,
    homographie_a,
    projeter,
    segments_court,
)
from tennisvision.models import decrire_modele
from tennisvision.tracking.detector import Detection, Tracker
from tennisvision.tracking.draw import BallTrail, draw_frame
from tennisvision.tracking.export import detections_to_dataframe, summarize
from tennisvision.validate import valider_fichier

logger = logging.getLogger(__name__)

PAS_LOG = 250  # fréquence du log de progression (en frames)
PAS_PROGRESSION = 10  # fréquence du rappel `progression` (en frames)
MODELE_BALLE_DEFAUT = "wasb_tennis"
SANS_BALLE = "aucun"  # valeur de `modele_balle` qui désactive la balle
MODELE_POSE_DEFAUT = "yolo11n_pose"
PAS_HISTOGRAMME = 5  # histogramme d'apparence des personnes candidates toutes les N frames


class SuiviObjets(Protocol):
    """Ce que le pipeline attend d'un tracker (permet d'en injecter un faux dans les tests)."""

    def update(self, frame_idx: int, image) -> list[Detection]:
        """Détecte et suit les objets d'une frame."""


class DetecteurDeBalle(Protocol):
    """Ce que le pipeline attend d'un détecteur de balle (un faux est injectable dans les tests)."""

    modele_decrit: dict

    def pousser(self, frame_idx: int, image) -> list[Candidat]:
        """Ajoute une image ; renvoie les candidats des images devenues prédites."""

    def terminer(self) -> list[Candidat]:
        """Prédit les images restantes."""


def _verifier_match(match: str | Path) -> Path:
    """Valide un `match.json` ; ValueError listant `emplacement : message` s'il est invalide."""
    chemin = Path(match)
    if not chemin.is_file():
        raise FileNotFoundError(f"Fichier match introuvable : {chemin}")
    # La validation se fait d'après le nom du fichier : on la passe sous le nom `match.json`
    with tempfile.TemporaryDirectory() as tmp:
        copie = Path(tmp) / "match.json"
        shutil.copyfile(chemin, copie)
        problemes = valider_fichier(copie)
    if problemes:
        details = "\n".join(
            f"  - {pb.emplacement} : {pb.message}" if pb.emplacement else f"  - {pb.message}"
            for pb in problemes
        )
        raise ValueError(f"match.json invalide ({chemin}) :\n{details}")
    return chemin


def _charger_masque(
    court: str | Path | None, masque: str | Path | None
) -> tuple[MasqueCourt | None, str | None]:
    """(masque, nom de sa source) ; `(None, None)` sans masque. `court` et `masque` : ValueError."""
    if court is not None and masque is not None:
        raise ValueError("`court` et `masque` s'excluent : donnez l'un ou l'autre")
    if court is not None:
        if not Path(court).is_file():
            raise FileNotFoundError(f"Fichier court introuvable : {court}")
        return MasqueCourt.depuis_court_json(court), "court.json"
    if masque is not None:
        if not Path(masque).is_file():
            raise FileNotFoundError(f"Fichier masque introuvable : {masque}")
        return MasqueCourt.depuis_polygone(masque), "polygone"
    return None, None


def _balle_desactivee(modele_balle: str | None) -> bool:
    return modele_balle is None or modele_balle.lower() == SANS_BALLE


def _seconde_passe(
    info,
    start: int,
    end: int,
    chemin: Path | None,
    dets_par_frame: dict[int, list[Detection]],
    positions_balle: dict[int, tuple[float, float, bool]],
    joueurs=None,
    segments=None,
    poseur=None,
    progression=None,
) -> None:
    """Seconde passe de décodage : pose des 2 joueurs (si `poseur`) et vidéo annotée (si
    `chemin`) avec personnes, traînée de la balle, étiquettes P1/P2 et minimap.

    `positions_balle` : `frame_idx` -> (x, y, interpolée) pour les frames où la balle est visible.
    `joueurs` : table `players.csv` (modifiée sur place par la pose).
    """
    sillage = BallTrail()
    writer = VideoWriter(chemin, (info.width, info.height), info.fps_nominal) if chemin else None
    lignes_par_frame: dict[int, list[int]] = {}
    if joueurs is not None:
        for i, f in enumerate(joueurs["frame_idx"].to_numpy()):
            lignes_par_frame.setdefault(int(f), []).append(i)
    frames = iter_frames(info.path, start, end)
    total = end - start + 1
    try:
        for idx, t_ms, image in frames:
            if progression is not None and (idx - start) % PAS_PROGRESSION == 0:
                progression("rendu", (idx - start) / total)
            lignes = lignes_par_frame.get(idx, [])
            h = homographie_a(segments, idx) if segments else None
            if poseur is not None and lignes:
                boites = joueurs.loc[
                    lignes, ["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]
                ].to_numpy()
                for i, kp in zip(lignes, poseur.estimer(image, boites), strict=True):
                    if kp is not None:
                        appliquer_pose(joueurs, i, kp, h)
            if writer is None:
                continue
            position = positions_balle.get(idx)
            if position is None:
                sillage.update(idx, None)
            else:
                sillage.update(idx, position[:2], interpole=position[2])
            sortie = draw_frame(image, dets_par_frame.get(idx, ()), sillage, idx, t_ms)
            positions_sol = {}
            for i in lignes:
                ligne = joueurs.loc[i]
                pid = ligne["player_id"]
                couleur = COULEURS.get(pid, (0, 0, 255))
                cv2.putText(
                    sortie,
                    pid,
                    (int(ligne["bbox_x1"]), max(12, int(ligne["bbox_y1"]) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    couleur,
                    2,
                    cv2.LINE_AA,
                )
                positions_sol[pid] = (ligne["foot_x_m"], ligne["foot_y_m"])
            if segments:
                dessiner_minimap(sortie, positions_sol)
            writer.write(sortie, t_ms)
    finally:
        frames.close()
        if writer is not None:
            writer.release()


def _histogrammes_candidats(image, dets: list[Detection], h, sortie: dict) -> None:
    """Histogramme d'apparence des personnes dont les pieds tombent dans le court étendu."""
    pieds_x = [(d.x1 + d.x2) / 2 for d in dets]
    pieds_y = [d.y2 for d in dets]
    x, y = projeter(h, pieds_x, pieds_y)
    for d, dedans in zip(dets, dans_court_etendu(x, y), strict=True):
        if dedans:
            hist = histogramme_torse(image, (d.x1, d.y1, d.x2, d.y2))
            if hist is not None:
                sortie[(d.frame_idx, d.track_id)] = hist


def analyze(
    video: str | Path,
    output_dir: str | Path | None = None,
    start: int = 0,
    end: int | None = None,
    model: str | None = None,
    conf: float = DEFAULT_CONF,
    device: str | None = None,
    imgsz: int = DEFAULT_IMGSZ,
    write_video: bool = True,
    match: str | Path | None = None,
    tracker: SuiviObjets | None = None,
    modele_balle: str | None = MODELE_BALLE_DEFAUT,
    seuil_balle: float = 0.5,
    court: str | Path | None = None,
    masque: str | Path | None = None,
    detecteur_balle: DetecteurDeBalle | None = None,
    params_trajectoire: ParamsTrajectoire | None = None,
    personnes: bool = True,
    architecture_balle: str | None = None,
    calibrer: bool = True,
    pose: bool = True,
    modele_pose: str | None = MODELE_POSE_DEFAUT,
    estimateur_pose=None,
    evenements: str | Path | None = None,
    cote_p1: str = "proche",
    inverser_joueurs: bool = False,
    pas_court_s: float = 5.0,
    progression: Callable[[str, float], None] | None = None,
) -> dict:
    """Analyse un intervalle de frames d'une vidéo et écrit les résultats.

    Produit dans `output_dir` : frames.parquet (index complet de la vidéo), tracks.csv (personnes
    seulement), ball.csv (balle), summary.json, annotated.mp4 (optionnel) et match.json (copie,
    si `match` est donné). Le dossier est créé après validation des bornes, du fichier `match`,
    du masque et chargement des modèles : un modèle absent lève `ModeleAbsent` avant toute
    écriture.

    Une seule passe de décodage alimente le tracker de personnes et le détecteur de balle ; la
    trajectoire de la balle est ensuite construite hors-ligne sur tout l'intervalle (`ball.csv`),
    puis la vidéo annotée est écrite en seconde passe.

    `tracker` est un objet avec `update(frame_idx, image) -> list[Detection]` ; None construit
    le `Tracker` YOLO. `personnes=False` saute le suivi des personnes (ni YOLO, ni tracks.csv).
    `modele_balle` est un nom du registre, un chemin de poids ou `None` / « aucun » (pas de
    balle) ; `detecteur_balle` (objet `pousser` / `terminer` / `modele_decrit`) remplace le
    `DetecteurBalle` construit d'après `modele_balle` (`architecture_balle` : `hrnet` ou `unet`,
    requise pour un fichier de poids local, par exemple issu de `ball train`). `court` (court.json) ou `masque`
    (polygone manuel) restreignent les candidats balle ; les deux ensemble sont refusés.

    Court et joueurs (Lot 5) : sans `court` ni `masque`, `calibrer=True` calibre le court sur
    l'intervalle (coins manuels de `match` en repli) et écrit `court.json`, qui sert aussi de
    masque pour la balle. Avec une calibration et le suivi des personnes, les 2 joueurs sont
    retenus et identifiés (`players.csv`) : `evenements` (events.json avec `game`/`set`/`point`)
    donne les changements de côté, `cote_p1` le côté de P1 au début (`proche` / `loin`),
    `inverser_joueurs` échange P1 et P2, `pas_court_s` règle le pas des contrôles de dérive. `pose` estime leurs 17 points clés (`modele_pose`, ou
    `estimateur_pose`, objet `estimer(image, boites)`).

    Retourne le contenu de summary.json (chemins relatifs au dossier de sortie) plus la clé
    `dossier` (chemin absolu, pour l'affichage uniquement).
    """
    info = probe(video)
    start, end = resolve_interval(info, start, end)
    if match is not None:
        match = _verifier_match(match)
    if cote_p1 not in ("proche", "loin"):
        raise ValueError("cote_p1 vaut `proche` ou `loin`")
    changements = None
    if evenements is not None:
        with open(evenements, encoding="utf-8") as f:
            changements = changements_de_cote(json.load(f).get("events", []))
    resultat_court = None
    if court is None and masque is None and calibrer:
        if progression is not None:
            progression("court", 0.0)
        resultat_court = calibrer_video(info.path, start, end, match_json=match, pas_s=pas_court_s)
    masque_court, source_masque = _charger_masque(court, masque)
    avec_balle = detecteur_balle is not None or not _balle_desactivee(modele_balle)
    if not personnes and not avec_balle:
        raise ValueError("rien à analyser : ni personnes, ni balle")
    if avec_balle and detecteur_balle is None:
        detecteur_balle = DetecteurBalle(
            modele_balle,
            device=device,
            seuil_score=seuil_balle,
            fps=info.fps_nominal,
            architecture=architecture_balle,
        )
    modele = None
    if personnes:
        if tracker is None:
            tracker = Tracker(model_path=model, conf=conf, device=device, imgsz=imgsz)
        modele = decrire_modele(model)

    out_dir = (
        Path(output_dir)
        if output_dir is not None
        else config.output_root() / f"{info.path.stem}_{start}-{end}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    chemin_court = None
    if resultat_court is not None:
        chemin_court = ecrire_court_json(resultat_court, out_dir / "court.json")
        if chemin_court is not None and avec_balle:
            try:
                masque_court, _ = _charger_masque(chemin_court, None)
                source_masque = "court.json (calibration automatique)"
            except ValueError as exc:  # caméra plus proche du fond que la marge du masque
                logger.warning("Masque balle non construit (%s) : balle sans masque", exc)
        elif resultat_court.message:
            logger.warning("Court : %s", resultat_court.message)
    fichier_court = chemin_court if chemin_court is not None else court
    segments = []
    if fichier_court is not None:
        with open(fichier_court, encoding="utf-8") as f:
            segments = segments_court(json.load(f))
    avec_joueurs = personnes and bool(segments)
    if avec_joueurs and pose and estimateur_pose is None and modele_pose is not None:
        from tennisvision.joueurs.pose import EstimateurPose

        estimateur_pose = EstimateurPose(modele_pose, device=device)
    if not pose:
        estimateur_pose = None
    histogrammes: dict = {}
    chemin_parquet = write_frames_parquet(info.path, out_dir / "frames.parquet")
    if match is not None:
        shutil.copyfile(match, out_dir / "match.json")

    toutes: list[Detection] = []
    candidats: list[Candidat] = []
    temps: dict[int, float] = {}
    total = end - start + 1
    frames = iter_frames(info.path, start, end)
    t0 = time.perf_counter()
    n_traitees = 0
    try:
        for idx, t_ms, image in frames:
            if personnes:
                dets = tracker.update(idx, image)
                toutes.extend(dets)
                if avec_joueurs and dets and (idx - start) % PAS_HISTOGRAMME == 0:
                    h = homographie_a(segments, idx)
                    if h is not None:
                        _histogrammes_candidats(image, dets, h, histogrammes)
            if avec_balle:
                candidats.extend(detecteur_balle.pousser(idx, image))
            temps[idx] = t_ms
            n_traitees += 1
            if progression is not None and n_traitees % PAS_PROGRESSION == 0:
                progression("analyse", n_traitees / total)
            if n_traitees % PAS_LOG == 0:
                cadence = n_traitees / (time.perf_counter() - t0)
                logger.info("%d/%d frames (%.1f fps)", n_traitees, total, cadence)
    finally:
        frames.close()

    table_balle = None
    bloc_balle = None
    chemin_ball = out_dir / "ball.csv"
    if avec_balle:
        candidats.extend(detecteur_balle.terminer())
        table_balle, diagnostic = construire_ball_csv_diagnostic(
            candidats, temps, info.height, masque_court, params_trajectoire
        )
        ecrire_ball_csv(table_balle, chemin_ball)
        bloc_balle = {
            "modele": getattr(detecteur_balle, "modele_decrit", None),
            "pas_temporel": getattr(detecteur_balle, "pas_temporel", 1),
            "seuil_score": seuil_balle,
            "taux_visible": int(table_balle["visible"].sum()) / n_traitees if n_traitees else 0.0,
            "n_detectes": diagnostic["n_detectes"],
            "n_interpoles": diagnostic["n_interpoles"],
            "diagnostic": diagnostic,
            "masque": source_masque,
        }

    df = detections_to_dataframe(toutes, temps)
    joueurs = None
    diagnostic_joueurs = None
    if avec_joueurs:
        joueurs, diagnostic_joueurs = construire_players(
            df, segments, info.fps_nominal, histogrammes, changements, cote_p1, inverser_joueurs
        )

    chemin_video = out_dir / "annotated.mp4"
    if write_video or (joueurs is not None and estimateur_pose is not None):
        dets_par_frame: dict[int, list[Detection]] = {}
        for det in toutes:
            dets_par_frame.setdefault(det.frame_idx, []).append(det)
        positions: dict[int, tuple[float, float, bool]] = {}
        if table_balle is not None:
            for ligne in table_balle[table_balle["visible"] == 1].itertuples():
                positions[int(ligne.frame_idx)] = (ligne.x, ligne.y, ligne.source == "interpolated")
        _seconde_passe(
            info,
            start,
            end,
            chemin_video if write_video else None,
            dets_par_frame,
            positions,
            joueurs,
            segments,
            estimateur_pose if joueurs is not None else None,
            progression,
        )
    duree = time.perf_counter() - t0  # de bout en bout : passe unique, post-traitement, vidéo

    chemin_players = out_dir / "players.csv"
    if joueurs is not None:
        ecrire_players_csv(joueurs, chemin_players)
    chemin_csv = out_dir / "tracks.csv"
    if personnes:
        df.to_csv(chemin_csv, index=False)

    # Bornes temporelles lues dans l'index (qui fait foi), pas parmi les frames décodées
    index = frame_index(info.path)
    resume = summarize(df, info, (start, end), n_traitees, (index[start], index[end]))
    if not personnes:  # pas de suivi de personnes : aucune statistique d'identités
        resume.pop("n_identites")
        resume.pop("top_identites")
    resume["modele"] = modele
    resume["balle"] = bloc_balle
    resume["court"] = (
        resultat_court.resume()
        if resultat_court is not None
        else ({"source": "fichier"} if court is not None else None)
    )
    if joueurs is not None:
        resume["joueurs"] = {
            **diagnostic_joueurs,
            "pose": estimateur_pose is not None,
            "modele_pose": decrire_modele(modele_pose)
            if estimateur_pose is not None and modele_pose
            else None,
            "cote_p1_initial": cote_p1,
            "inverse": inverser_joueurs,
        }
    else:
        resume["joueurs"] = None
    resume["version_tennisvision"] = __version__
    resume["duree_traitement_s"] = round(duree, 2)
    resume["fps_traitement"] = round(n_traitees / duree, 2) if duree > 0 else 0.0
    resume["sorties"] = {
        "annotated": chemin_video.name if write_video else None,
        "tracks": chemin_csv.name if personnes else None,
        "ball": chemin_ball.name if avec_balle else None,
        "frames": chemin_parquet.name,
        "summary": "summary.json",
        "match": "match.json" if match is not None else None,
        "court": chemin_court.name if chemin_court is not None else None,
        "players": chemin_players.name if joueurs is not None else None,
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(resume, f, indent=2, ensure_ascii=False)
    return {**resume, "dossier": str(out_dir.resolve())}
