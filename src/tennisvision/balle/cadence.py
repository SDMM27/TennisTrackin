"""Test 30 / 60 fps : une vidéo à 60 fps annotée, décimée à 30 fps, comparée à elle-même.

La décimation garde une frame sur deux **sans réencoder** (les mêmes images décodées, donc la
même qualité) : seule la cadence change. Trois mesures, au protocole du banc (`eval.balle`) :

- `60fps_toutes` : suivi à pleine cadence, évalué sur toutes les frames annotées ;
- `60fps_paires` : le même suivi, évalué seulement sur les frames gardées à 30 fps ;
- `30fps_paires` : suivi sur une frame sur deux (le détecteur reçoit `fps / 2`), évalué sur ces
  mêmes frames.

`60fps_paires` contre `30fps_paires` compare les deux cadences à frames évaluées identiques.
La détection des rebonds et des frappes (Lots 6 et 8) n'existe pas encore : seule la balle est
comparée ici ; la commande sera à relancer quand elles le seront.
"""

import json
from pathlib import Path

import pandas as pd

from tennisvision.balle.detecteur import DetecteurBalle
from tennisvision.balle.trajectoire import construire_ball_csv_diagnostic
from tennisvision.eval.balle import evaluer_balle, lire_ball_csv
from tennisvision.io.video import iter_frames, probe


def _suivre(video, fps: float, pas: int, modele, device, architecture, seuil) -> pd.DataFrame:
    info = probe(video)
    detecteur = DetecteurBalle(
        modele, device=device, seuil_score=seuil, fps=fps, architecture=architecture
    )
    candidats, temps = [], {}
    for idx, t_ms, image in iter_frames(info.path, 0, None, step=pas):
        candidats.extend(detecteur.pousser(idx, image))
        temps[idx] = t_ms
    candidats.extend(detecteur.terminer())
    table, _ = construire_ball_csv_diagnostic(candidats, temps, info.height)
    return table


def comparer_cadences(
    video: str | Path,
    verite: str | Path,
    modele: str = "wasb_tennis",
    device: str | None = None,
    architecture: str | None = None,
    seuil: float = 0.5,
    dossier_sortie: str | Path | None = None,
) -> dict:
    """Mesure la balle à la cadence d'origine et décimée d'un facteur 2 (voir le module)."""
    info = probe(video)
    gt = lire_ball_csv(verite)
    gt_paires = gt[gt["frame_idx"] % 2 == 0]
    pleine = _suivre(video, info.fps_nominal, 1, modele, device, architecture, seuil)
    decimee = _suivre(video, info.fps_nominal / 2, 2, modele, device, architecture, seuil)
    resultat = {
        "video": info.path.name,
        "fps_nominal": info.fps_nominal,
        "hauteur_image": info.height,
        "n_frames_gt": len(gt),
        "n_frames_gt_paires": len(gt_paires),
        "60fps_toutes": evaluer_balle(pleine, gt, info.height),
        "60fps_paires": evaluer_balle(pleine, gt_paires, info.height),
        "30fps_paires": evaluer_balle(decimee, gt_paires, info.height),
    }
    if info.fps_nominal < 50:
        resultat["avertissement"] = (
            f"vidéo à {info.fps_nominal:g} fps : la comparaison porte sur "
            f"{info.fps_nominal:g} contre {info.fps_nominal / 2:g} fps, pas 60 contre 30"
        )
    if dossier_sortie is not None:
        dossier = Path(dossier_sortie)
        dossier.mkdir(parents=True, exist_ok=True)
        pleine.to_csv(dossier / "ball_pleine.csv", index=False)
        decimee.to_csv(dossier / "ball_decimee.csv", index=False)
        with open(dossier / "cadence.json", "w", encoding="utf-8") as f:
            json.dump(resultat, f, indent=2, ensure_ascii=False)
    return resultat
