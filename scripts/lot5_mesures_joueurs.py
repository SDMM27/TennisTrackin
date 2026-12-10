"""Lot 5 : mesures joueurs sur TenniSet, à partir de sorties de `tennisvision analyze`.

1. **Points échantillonnés** (`<runs>/<point_id>/`, analyse d'un point TenniSet) : calibration
   automatique réussie ou non, part des frames du point couvertes par un segment de court (les
   intervalles TenniSet contiennent des gros plans et des ralentis, sans court), part des
   **frames de jeu** (couvertes par le court) où les 2 joueurs sont retenus, part des lignes
   joueurs avec une pose, et deux planches de contrôle : recadrages des joueurs retenus (3 frames
   par point), pour vérifier qu'aucune personne hors court n'est retenue, et frames **non**
   couvertes, pour vérifier qu'elles ne montrent pas le court.
2. **Identité sur un long intervalle** (`<runs>/identite_<V>/`, plusieurs jeux d'affilée, sans
   `--events`) : pour chaque point TenniSet de l'intervalle, le joueur proche prédit (P1/P2 du
   pipeline) est comparé au joueur proche de la vérité (champ `Near` de la manche TenniSet, puis
   changement de côté après chaque jeu impair). Comme le pipeline fixe P1 = joueur proche au
   début, on compte les points en désaccord avec la correspondance majoritaire : ce sont les
   échanges d'identité. On donne aussi le même compte avec la logique de changement de côté
   appliquée aux sélections du pipeline (`--events` avec les jeux de la vérité) : elle reproduit
   par construction la règle de la vérité, la mesure contrôle donc la sélection proche/loin.

Usage : python scripts/lot5_mesures_joueurs.py <runs> <events_dir> <sortie>
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from tennisvision.datasets.tenniset import _trouver_joueurs, load_points
from tennisvision.io.video import lire_frames
from tennisvision.joueurs.identite import attribuer_identites, changements_de_cote


def mesurer_points(runs: Path, sortie: Path) -> dict:
    points = load_points("data/annotations/points.txt").set_index("point_id")
    par_point, vignettes, non_couvertes = {}, [], []
    rng = np.random.default_rng(0)
    for dossier in sorted(d for d in runs.glob("P*") if (d / "summary.json").is_file()):
        resume = json.loads((dossier / "summary.json").read_text(encoding="utf-8"))
        pt = points.loc[dossier.name]
        n_frames = int(pt["end"] - pt["start"] + 1)
        bloc = {
            "video": pt["video"],
            "n_frames": n_frames,
            "calibration_auto": bool(resume["court"] and resume["court"]["n_segments"] > 0),
            "confiance_court": resume["court"] and resume["court"]["confiance_min"],
        }
        couvertes: set[int] = set()
        if resume["sorties"].get("court"):
            court = json.loads((dossier / "court.json").read_text(encoding="utf-8"))
            for seg in court["segments"]:
                fin = seg["valid_to_frame"] if seg["valid_to_frame"] is not None else pt["end"]
                couvertes.update(range(seg["valid_from_frame"], int(fin) + 1))
        couvertes &= set(range(int(pt["start"]), int(pt["end"]) + 1))
        bloc["n_frames_de_jeu"] = len(couvertes)
        bloc["pct_frames_couvertes_court"] = round(100 * len(couvertes) / n_frames, 2)
        hors = sorted(set(range(int(pt["start"]), int(pt["end"]) + 1)) - couvertes)
        if hors:
            for f in lire_frames(Path(f"data/videos/{pt['video']}.mp4"), [hors[len(hors) // 2]]):
                non_couvertes.append(cv2.resize(f.image, (160, 90)))
        chemin = dossier / "players.csv"
        if chemin.is_file():
            joueurs = pd.read_csv(chemin)
            par_frame = joueurs.groupby("frame_idx")["player_id"].nunique()
            deux = int(par_frame[par_frame.index.isin(couvertes)].eq(2).sum())
            bloc["n_frames_de_jeu_deux_joueurs"] = deux
            bloc["pct_frames_deux_joueurs"] = round(100 * deux / max(1, len(couvertes)), 2)
            bloc["pct_lignes_avec_pose"] = round(100 * joueurs["kp0_c"].notna().mean(), 2)
            bloc["n_suivis_retenus"] = int(joueurs["track_id"].nunique())
            bloc["n_personnes_suivies"] = resume["n_identites"]
            frames = sorted(rng.choice(joueurs["frame_idx"].unique(), 3, replace=False))
            video = Path(f"data/videos/{pt['video']}.mp4")
            for f in lire_frames(video, frames):
                for _, ligne in joueurs[joueurs["frame_idx"] == f.idx].iterrows():
                    x1, y1 = int(max(0, ligne["bbox_x1"] - 10)), int(max(0, ligne["bbox_y1"] - 10))
                    x2, y2 = int(ligne["bbox_x2"] + 10), int(ligne["bbox_y2"] + 10)
                    vignette = cv2.resize(f.image[y1:y2, x1:x2], (60, 120))
                    cv2.putText(
                        vignette,
                        ligne["player_id"],
                        (2, 12),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (0, 255, 255),
                        1,
                    )
                    vignettes.append(vignette)
        else:
            bloc["n_frames_de_jeu_deux_joueurs"] = 0
            bloc["pct_frames_deux_joueurs"] = 0.0 if couvertes else None
        par_point[dossier.name] = bloc
    if non_couvertes:
        while len(non_couvertes) % 6:
            non_couvertes.append(np.zeros_like(non_couvertes[0]))
        cv2.imwrite(
            str(sortie / "planche_frames_sans_court.jpg"),
            np.vstack(
                [np.hstack(non_couvertes[i : i + 6]) for i in range(0, len(non_couvertes), 6)]
            ),
            [cv2.IMWRITE_JPEG_QUALITY, 80],
        )
    if vignettes:
        par_ligne = 24
        while len(vignettes) % par_ligne:
            vignettes.append(np.zeros_like(vignettes[0]))
        lignes = [
            np.hstack(vignettes[i : i + par_ligne]) for i in range(0, len(vignettes), par_ligne)
        ]
        cv2.imwrite(
            str(sortie / "planche_joueurs.jpg"), np.vstack(lignes), [cv2.IMWRITE_JPEG_QUALITY, 80]
        )
    calibres = [b for b in par_point.values() if b["calibration_auto"]]
    de_jeu = sum(b["n_frames_de_jeu"] for b in par_point.values())
    total = sum(b["n_frames"] for b in par_point.values())
    return {
        "n_points": len(par_point),
        "pct_points_calibres_sans_intervention": round(100 * len(calibres) / len(par_point), 1),
        "pct_frames_couvertes_court": round(100 * de_jeu / total, 2),
        "pct_frames_deux_joueurs": round(
            100 * sum(b["n_frames_de_jeu_deux_joueurs"] for b in par_point.values()) / de_jeu, 2
        ),
        "pct_frames_deux_joueurs_min_point": min(
            b["pct_frames_deux_joueurs"]
            for b in par_point.values()
            if b["pct_frames_deux_joueurs"] is not None
        ),
        "pct_lignes_avec_pose": round(
            float(np.mean([b.get("pct_lignes_avec_pose", 0) for b in par_point.values()])), 2
        ),
        "par_point": par_point,
    }


def _proche_par_point(joueurs: pd.DataFrame, debut: int, fin: int) -> str | None:
    lignes = joueurs[(joueurs["frame_idx"] >= debut) & (joueurs["frame_idx"] <= fin)]
    proches = lignes[lignes["foot_y_m"] > 0]["player_id"]
    return proches.mode().iloc[0] if len(proches) else None


def mesurer_identite(dossier: Path, events_dir: Path) -> dict:
    resume = json.loads((dossier / "summary.json").read_text(encoding="utf-8"))
    video = resume["video"].removesuffix(".mp4")
    debut, fin = resume["intervalle"]
    annot = json.loads(Path(f"data/annotations/{video}.json").read_text(encoding="utf-8"))
    classes = annot["classes"]
    ids = _trouver_joueurs(classes)
    evenements = json.loads((events_dir / video / "events.json").read_text(encoding="utf-8"))
    changements = np.array(changements_de_cote(evenements["events"]))
    manches = sorted(classes["Set"], key=lambda m: m["start"])
    joueurs = pd.read_csv(dossier / "players.csv")
    # Logique de changement de côté appliquée aux mêmes sélections (proche/loin par les pieds)
    selection = joueurs.assign(cote=np.where(joueurs["foot_y_m"] > 0, "proche", "loin"))
    avec_cotes, _ = attribuer_identites(
        selection.drop(columns="player_id"), resume["fps_nominal"], None, list(changements)
    )
    comparaisons = []
    for pt in sorted(classes["Point"], key=lambda p: p["start"]):
        if pt["start"] < debut or pt["end"] > fin:
            continue
        manche = next(m for m in manches if m["start"] <= pt["start"] <= m["end"])
        avant = int(((changements > manche["start"]) & (changements < pt["start"])).sum())
        near = manche["custom"]["Near"]
        autre = next(n for n in ids if n != near)
        vrai = ids[near] if avant % 2 == 0 else ids[autre]
        comparaisons.append(
            {
                "point": pt["name"],
                "frames": [int(pt["start"]), int(pt["end"])],
                "proche_verite": vrai,
                "proche_apparence": _proche_par_point(joueurs, pt["start"], pt["end"]),
                "proche_cotes": _proche_par_point(avec_cotes, pt["start"], pt["end"]),
            }
        )

    def echanges(cle: str) -> dict:
        valides = [c for c in comparaisons if c[cle] is not None]
        accord = sum(c[cle] == c["proche_verite"] for c in valides)
        return {
            "n_points": len(valides),
            "n_points_sans_joueur_proche": len(comparaisons) - len(valides),
            "echanges_identite": min(accord, len(valides) - accord),
        }

    return {
        "video": video,
        "intervalle": [debut, fin],
        "n_changements_de_cote": int(((changements >= debut) & (changements <= fin)).sum()),
        "apparence_seule": echanges("proche_apparence"),
        "avec_changements_de_cote": echanges("proche_cotes"),
        "diagnostic_pipeline": resume["joueurs"],
        "par_point": comparaisons,
    }


def main(runs: Path, events_dir: Path, sortie: Path) -> None:
    sortie.mkdir(parents=True, exist_ok=True)
    resultat = {"points": mesurer_points(runs, sortie)}
    for dossier in sorted(runs.glob("identite_*")):
        if (dossier / "players.csv").is_file():
            resultat[dossier.name] = mesurer_identite(dossier, events_dir)
    with open(sortie / "joueurs.json", "w", encoding="utf-8") as f:
        json.dump(resultat, f, indent=2, ensure_ascii=False, default=str)
    copie = {k: {kk: vv for kk, vv in v.items() if kk != "par_point"} for k, v in resultat.items()}
    print(json.dumps(copie, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
