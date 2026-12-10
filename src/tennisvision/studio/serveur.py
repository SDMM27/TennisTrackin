"""Studio : interface web locale pour lancer `analyze` et consulter les résultats.

Serveur HTTP de la bibliothèque standard, lié à 127.0.0.1 (jamais exposé au réseau). Un dossier
de travail contient `videos/` (vidéos importées depuis le navigateur ou copiées à la main) et
`analyses/<id>/` (sorties de `analyze` + `etat.json`). Une seule analyse tourne à la fois, dans
un fil d'exécution ; la page interroge `/api/analyses/<id>` pour suivre la progression.
"""

from __future__ import annotations

import json
import logging
import mimetypes
import re
import shutil
import threading
import time
import traceback
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from tennisvision.io.video import probe

logger = logging.getLogger(__name__)

EXTENSIONS_VIDEO = {".mp4", ".mov", ".m4v", ".mkv", ".avi"}
TAILLE_BLOC = 1 << 20
HOTES_LOCAUX = {"127.0.0.1", "localhost", "::1"}
# Part de la barre de progression donnée à chaque étape (calibration, passe unique, rendu).
ETAPES = {"court": (0.0, 0.05), "analyse": (0.05, 0.75), "rendu": (0.75, 1.0)}


def nom_sur(nom: str) -> str:
    """Nom de fichier sans chemin ni caractère douteux (garde l'extension)."""
    nom = Path(nom.replace("\\", "/")).name
    nom = re.sub(r"[^\w.\-]+", "_", nom, flags=re.UNICODE).strip("._")
    return nom or "video"


def chemin_dans(racine: Path, relatif: str) -> Path | None:
    """`racine / relatif` s'il reste dans `racine`, sinon None (pas de `..`)."""
    cible = (racine / relatif).resolve()
    return cible if cible.is_relative_to(racine.resolve()) else None


class Studio:
    """État du studio : dossier de travail et analyse en cours."""

    def __init__(self, dossier: Path, analyse=None):
        self.dossier = Path(dossier)
        self.videos = self.dossier / "videos"
        self.analyses = self.dossier / "analyses"
        self.videos.mkdir(parents=True, exist_ok=True)
        self.analyses.mkdir(parents=True, exist_ok=True)
        self._verrou = threading.Lock()
        self._en_cours: str | None = None
        self._etats: dict[str, dict] = {}
        if analyse is None:  # import tardif : torch/ultralytics seulement au besoin
            from tennisvision.pipeline import analyze as analyse
        self._analyse = analyse
        self._reprendre_interrompues()

    # --- vidéos ----------------------------------------------------------------------------
    def lister_videos(self) -> list[dict]:
        sortie = []
        for chemin in sorted(self.videos.iterdir()):
            if chemin.suffix.lower() not in EXTENSIONS_VIDEO:
                continue
            try:
                info = probe(chemin)
            except Exception as exc:  # noqa: BLE001 - vidéo illisible : montrée quand même
                sortie.append({"nom": chemin.name, "erreur": str(exc)})
                continue
            sortie.append(
                {
                    "nom": chemin.name,
                    "duree_s": round(info.duration_ms / 1000, 2),
                    "fps": round(info.fps_nominal, 2),
                    "n_frames": info.n_frames,
                    "largeur": info.width,
                    "hauteur": info.height,
                    "taille_mo": round(chemin.stat().st_size / 1e6, 1),
                }
            )
        return sortie

    def recevoir_video(self, nom: str, flux, longueur: int) -> str:
        if longueur <= 0:
            raise ValueError("fichier vide")
        nom = nom_sur(nom)
        if Path(nom).suffix.lower() not in EXTENSIONS_VIDEO:
            raise ValueError(f"extension non prise en charge : {Path(nom).suffix or '(aucune)'}")
        cible = self.videos / nom
        base, ext, n = cible.stem, cible.suffix, 1
        while cible.exists():
            n += 1
            cible = self.videos / f"{base}_{n}{ext}"
        partiel = cible.with_suffix(cible.suffix + ".part")
        reste = longueur
        with open(partiel, "wb") as f:
            while reste > 0:
                bloc = flux.read(min(TAILLE_BLOC, reste))
                if not bloc:
                    break
                f.write(bloc)
                reste -= len(bloc)
        if reste:
            partiel.unlink(missing_ok=True)
            raise ValueError("envoi interrompu")
        partiel.replace(cible)
        return cible.name

    # --- analyses --------------------------------------------------------------------------
    def _ecrire_etat(self, ident: str, etat: dict) -> None:
        self._etats[ident] = etat
        chemin = self.analyses / ident / "etat.json"
        chemin.write_text(json.dumps(etat, ensure_ascii=False, indent=2), encoding="utf-8")

    def _dossier(self, ident: str) -> Path | None:
        dossier = chemin_dans(self.analyses, nom_sur(ident))
        return None if dossier is None or dossier == self.analyses.resolve() else dossier

    def etat(self, ident: str) -> dict | None:
        if ident in self._etats:
            return dict(self._etats[ident])
        dossier = self._dossier(ident)
        chemin = dossier / "etat.json" if dossier is not None else None
        if chemin is None or not chemin.is_file():
            return None
        try:
            return json.loads(chemin.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def _reprendre_interrompues(self) -> None:
        """Une analyse « en cours » au démarrage a été coupée (studio fermé) : erreur."""
        for chemin in self.analyses.glob("*/etat.json"):
            try:
                etat = json.loads(chemin.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if etat.get("statut") in {"en_attente", "en_cours"}:
                etat.update(statut="erreur", message="analyse interrompue (studio fermé)")
                chemin.write_text(json.dumps(etat, ensure_ascii=False, indent=2), "utf-8")

    def lister_analyses(self) -> list[dict]:
        sortie = []
        for dossier in self.analyses.iterdir():
            etat = self.etat(dossier.name) if dossier.is_dir() else None
            if etat is not None:
                sortie.append({**etat, "resume": self.resume(dossier.name)})
        return sorted(sortie, key=lambda e: e.get("cree", ""), reverse=True)

    def resume(self, ident: str) -> dict | None:
        dossier = self._dossier(ident)
        chemin = dossier / "summary.json" if dossier is not None else None
        if chemin is None or not chemin.is_file():
            return None
        try:
            return json.loads(chemin.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def lancer(self, demande: dict) -> str:
        video = self.videos / nom_sur(str(demande.get("video", "")))
        if not video.is_file():
            raise ValueError("vidéo introuvable dans le studio")
        info = probe(video)
        fps = info.fps_nominal or 25.0
        try:
            debut_s = float(demande.get("debut_s") or 0)
            fin_s = demande.get("fin_s")
            fin_s = None if fin_s in (None, "") else float(fin_s)
        except (TypeError, ValueError):
            raise ValueError("début et fin doivent être des nombres de secondes") from None
        if fin_s is not None and fin_s <= debut_s:
            raise ValueError("la fin doit être après le début")
        start = max(0, round(debut_s * fps))
        end = None if fin_s is None else max(start, round(fin_s * fps))
        if start >= info.n_frames:
            raise ValueError(
                f"le début ({debut_s} s) dépasse la vidéo ({info.duration_ms / 1000:.1f} s)"
            )
        options = {
            "pose": bool(demande.get("pose", True)),
            "court": bool(demande.get("court", True)),
            "balle": bool(demande.get("balle", True)),
            "video": bool(demande.get("video_annotee", True)),
        }
        with self._verrou:
            if self._en_cours is not None:
                raise RuntimeError("une analyse est déjà en cours")
            base = datetime.now().strftime("%Y%m%d-%H%M%S") + "_" + video.stem[:40]
            ident, n = base, 1
            while (self.analyses / ident).exists():
                n += 1
                ident = f"{base}_{n}"
            (self.analyses / ident).mkdir(parents=True)
            self._en_cours = ident
        etat = {
            "id": ident,
            "video": video.name,
            "debut_s": debut_s,
            "fin_s": None if end is None else round(end / fps, 2),
            "start": start,
            "end": end,
            "options": options,
            "statut": "en_attente",
            "etape": None,
            "avancement": 0.0,
            "message": "",
            "cree": datetime.now().isoformat(timespec="seconds"),
        }
        self._ecrire_etat(ident, etat)
        threading.Thread(target=self._executer, args=(ident, video), daemon=True).start()
        return ident

    def _executer(self, ident: str, video: Path) -> None:
        etat = self._etats[ident]
        sortie = self.analyses / ident
        t0 = time.perf_counter()
        dernier = [0.0]

        def progression(etape: str, part: float) -> None:
            a, b = ETAPES.get(etape, (0.0, 1.0))
            etat.update(statut="en_cours", etape=etape, avancement=round(a + (b - a) * part, 4))
            if time.perf_counter() - dernier[0] > 1.0:  # pas d'écriture disque à chaque frame
                dernier[0] = time.perf_counter()
                self._ecrire_etat(ident, etat)

        try:
            etat.update(statut="en_cours", etape="chargement")
            self._ecrire_etat(ident, etat)
            o = etat["options"]
            sans_balle = {} if o["balle"] else {"modele_balle": "aucun"}
            self._analyse(
                video,
                output_dir=sortie,
                start=etat["start"],
                end=etat["end"],
                write_video=o["video"],
                calibrer=o["court"],
                pose=o["pose"],
                progression=progression,
                **sans_balle,
            )
            etat.update(statut="termine", etape=None, avancement=1.0)
        except Exception as exc:  # noqa: BLE001 - toute erreur doit finir dans etat.json
            logger.error("Analyse %s : %s", ident, traceback.format_exc())
            etat.update(statut="erreur", message=f"{type(exc).__name__} : {exc}")
        finally:
            etat["duree_s"] = round(time.perf_counter() - t0, 1)
            self._ecrire_etat(ident, etat)
            with self._verrou:
                self._en_cours = None

    def supprimer(self, ident: str) -> None:
        if ident == self._en_cours:
            raise RuntimeError("analyse en cours")
        dossier = self._dossier(ident)
        if dossier is None or not dossier.is_dir():
            raise FileNotFoundError(ident)
        shutil.rmtree(dossier)
        self._etats.pop(ident, None)


def _page() -> bytes:
    return resources.files("tennisvision.studio").joinpath("page.html").read_bytes()


class Gestionnaire(BaseHTTPRequestHandler):
    studio: Studio
    server_version = "TennisTrackinStudio"

    def log_message(self, fmt, *args):  # journal discret (pas une ligne par requête)
        logger.debug(fmt, *args)

    # --- réponses --------------------------------------------------------------------------
    def _json(self, donnees, statut: int = 200) -> None:
        corps = json.dumps(donnees, ensure_ascii=False).encode("utf-8")
        self.send_response(statut)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(corps)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(corps)

    def _erreur(self, statut: int, message: str) -> None:
        self._json({"erreur": message}, statut)

    def _fichier(self, chemin: Path) -> None:
        """Fichier avec prise en charge de `Range` (lecture et avance rapide dans la vidéo)."""
        taille = chemin.stat().st_size
        type_mime = mimetypes.guess_type(chemin.name)[0] or "application/octet-stream"
        debut, fin = 0, taille - 1
        plage = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if plage and (plage[1] or plage[2]):
            if plage[1]:
                debut = int(plage[1])
                fin = int(plage[2]) if plage[2] else fin
            else:
                debut = max(0, taille - int(plage[2]))
            fin = min(fin, taille - 1)
            if debut > fin:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{taille}")
                self.end_headers()
                return
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Range", f"bytes {debut}-{fin}/{taille}")
        else:
            self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", type_mime)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(fin - debut + 1))
        self.end_headers()
        with open(chemin, "rb") as f:
            f.seek(debut)
            reste = fin - debut + 1
            try:
                while reste > 0:
                    bloc = f.read(min(TAILLE_BLOC, reste))
                    if not bloc:
                        break
                    self.wfile.write(bloc)
                    reste -= len(bloc)
            except (BrokenPipeError, ConnectionResetError):  # le navigateur a annulé la plage
                pass

    # --- protections ----------------------------------------------------------------------
    def _hote_local(self, vider: bool = False) -> bool:
        """Refuse un `Host` étranger (rebinding DNS : un site qui se ferait passer pour local)."""
        hote = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
        if hote in HOTES_LOCAUX:
            return True
        if vider:
            self._vider_corps()
        self._erreur(403, "hôte non autorisé")
        return False

    def _ecriture_autorisee(self) -> bool:
        """Les écritures exigent l'en-tête `X-Studio` : un autre site ne peut pas l'envoyer sans
        une requête préalable CORS, que le studio n'accepte jamais."""
        if self._hote_local(vider=True):
            if self.headers.get("X-Studio") == "1":
                return True
            self._vider_corps()
            self._erreur(403, "en-tête X-Studio manquant")
        return False

    def _vider_corps(self) -> None:
        """Lit le corps d'une requête refusée : répondre sans l'avoir lu fait couper la
        connexion par Windows avant que le client ne lise la réponse. Au-delà d'un petit
        corps, la connexion est simplement fermée."""
        longueur = int(self.headers.get("Content-Length") or 0)
        if 0 < longueur <= TAILLE_BLOC:
            self.rfile.read(longueur)
        elif longueur:
            self.close_connection = True

    # --- routes ----------------------------------------------------------------------------
    def do_GET(self):
        if not self._hote_local():
            return
        url = urlparse(self.path)
        chemin = unquote(url.path)
        s = self.studio
        if chemin in ("/", "/index.html"):
            corps = _page()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(corps)))
            self.end_headers()
            self.wfile.write(corps)
        elif chemin == "/api/videos":
            self._json(s.lister_videos())
        elif chemin == "/api/analyses":
            self._json(s.lister_analyses())
        elif m := re.fullmatch(r"/api/analyses/([^/]+)", chemin):
            etat = s.etat(m[1])
            if etat is None:
                return self._erreur(404, "analyse inconnue")
            self._json({**etat, "resume": s.resume(m[1])})
        elif m := re.fullmatch(r"/fichiers/([^/]+)/(.+)", chemin):
            cible = chemin_dans(s.analyses / nom_sur(m[1]), m[2])
            if cible is None or not cible.is_file():
                return self._erreur(404, "fichier introuvable")
            self._fichier(cible)
        elif m := re.fullmatch(r"/videos/([^/]+)", chemin):
            cible = chemin_dans(s.videos, nom_sur(m[1]))
            if cible is None or not cible.is_file():
                return self._erreur(404, "vidéo introuvable")
            self._fichier(cible)
        else:
            self._erreur(404, "introuvable")

    def do_POST(self):
        if not self._ecriture_autorisee():
            return
        url = urlparse(self.path)
        longueur = int(self.headers.get("Content-Length") or 0)
        try:
            if url.path == "/api/videos":
                nom = parse_qs(url.query).get("nom", [""])[0]
                if Path(nom_sur(nom)).suffix.lower() not in EXTENSIONS_VIDEO:
                    self._vider_corps()  # refus avant lecture : voir `_vider_corps`
                self._json({"nom": self.studio.recevoir_video(nom, self.rfile, longueur)}, 201)
            elif url.path == "/api/analyses":
                demande = json.loads(self.rfile.read(longueur) or b"{}")
                self._json({"id": self.studio.lancer(demande)}, 202)
            else:
                self._erreur(404, "introuvable")
        except RuntimeError as exc:
            self._erreur(409, str(exc))
        except (ValueError, OverflowError, json.JSONDecodeError) as exc:
            self._erreur(400, str(exc))
        except Exception as exc:  # noqa: BLE001 - toujours une réponse JSON au navigateur
            logger.error("Requête %s : %s", self.path, traceback.format_exc())
            self._erreur(500, f"{type(exc).__name__} : {exc}")

    def do_DELETE(self):
        if not self._ecriture_autorisee():
            return
        m = re.fullmatch(r"/api/analyses/([^/]+)", unquote(urlparse(self.path).path))
        if not m:
            return self._erreur(404, "introuvable")
        try:
            self.studio.supprimer(m[1])
            self._json({"ok": True})
        except RuntimeError as exc:
            self._erreur(409, str(exc))
        except FileNotFoundError:
            self._erreur(404, "analyse inconnue")


def creer_serveur(studio: Studio, port: int = 8765) -> ThreadingHTTPServer:
    gestionnaire = type("GestionnaireStudio", (Gestionnaire,), {"studio": studio})
    return ThreadingHTTPServer(("127.0.0.1", port), gestionnaire)


def lancer_studio(dossier: Path, port: int = 8765, ouvrir: bool = True) -> None:
    studio = Studio(dossier)
    serveur = creer_serveur(studio, port)
    url = f"http://127.0.0.1:{serveur.server_address[1]}/"
    print(f"Studio TennisTrackin : {url}")
    print(f"Dossier de travail : {studio.dossier.resolve()}")
    print("Ctrl+C pour arrêter.")
    if ouvrir:
        webbrowser.open(url)
    try:
        serveur.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        serveur.server_close()
