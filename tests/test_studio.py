"""Studio web local : API HTTP avec une fausse analyse (aucun modèle)."""

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from tennisvision.io.video import probe
from tennisvision.studio import Studio, creer_serveur
from tennisvision.studio.serveur import chemin_dans, nom_sur


def fausse_analyse(appels, bloquer=None):
    def analyse(video, output_dir, start, end, progression, **options):
        appels.append({"video": Path(video).name, "start": start, "end": end, **options})
        progression("court", 0.0)
        progression("analyse", 0.5)
        if bloquer is not None:
            bloquer.wait(5)
        if options.get("modele_balle") == "plantage":
            raise RuntimeError("boum")
        sortie = Path(output_dir)
        (sortie / "annotated.mp4").write_bytes(bytes(range(256)) * 4)
        (sortie / "players.csv").write_text("frame_idx,player_id,foot_x_m,foot_y_m\n0,P1,0,10\n")
        resume = {"sorties": {"annotated": "annotated.mp4", "players": "players.csv"}}
        (sortie / "summary.json").write_text(json.dumps(resume))
        progression("rendu", 1.0)
        return resume

    return analyse


@pytest.fixture
def serveur(tmp_path):
    def demarrer(analyse):
        studio = Studio(tmp_path / "studio", analyse=analyse)
        srv = creer_serveur(studio, port=0)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        demarres.append(srv)
        return studio, f"http://127.0.0.1:{srv.server_address[1]}"

    demarres = []
    yield demarrer
    for srv in demarres:
        srv.shutdown()
        srv.server_close()


def requete(url, donnees=None, methode=None, entetes=None):
    corps = json.dumps(donnees).encode() if isinstance(donnees, dict) else donnees
    entetes = {"X-Studio": "1", **(entetes or {})}
    req = urllib.request.Request(url, data=corps, method=methode, headers=entetes)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read(), dict(r.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), dict(exc.headers)


def attendre_fin(base, ident):
    for _ in range(100):
        _, corps, _ = requete(f"{base}/api/analyses/{ident}")
        etat = json.loads(corps)
        if etat["statut"] in {"termine", "erreur"}:
            return etat
        time.sleep(0.05)
    raise AssertionError("analyse jamais terminée")


def test_nom_sur_et_chemin_dans(tmp_path):
    assert nom_sur("../../etc/passwd") == "passwd"
    assert nom_sur("C:\\x\\Mon match 1.mp4") == "Mon_match_1.mp4"
    assert nom_sur("..") == "video"
    assert chemin_dans(tmp_path, "../dehors") is None
    assert chemin_dans(tmp_path, "a/b.txt") == (tmp_path / "a/b.txt").resolve()


def test_parcours_complet(serveur, video_synthetique):
    appels = []
    studio, base = serveur(fausse_analyse(appels))

    statut, corps, _ = requete(f"{base}/")
    assert statut == 200 and b"TennisTrackin" in corps

    statut, corps, _ = requete(
        f"{base}/api/videos?nom=Mon%20match.mp4", video_synthetique.read_bytes()
    )
    assert statut == 201 and json.loads(corps)["nom"] == "Mon_match.mp4"
    _, corps, _ = requete(f"{base}/api/videos")
    (video,) = json.loads(corps)
    assert video["nom"] == "Mon_match.mp4" and video["n_frames"] > 0

    demande = {"video": "Mon_match.mp4", "debut_s": 0, "fin_s": 0.4, "balle": False, "pose": False}
    statut, corps, _ = requete(f"{base}/api/analyses", demande)
    assert statut == 202
    ident = json.loads(corps)["id"]
    etat = attendre_fin(base, ident)
    assert etat["statut"] == "termine" and etat["avancement"] == 1.0
    assert etat["resume"]["sorties"]["players"] == "players.csv"
    (appel,) = appels
    assert appel["start"] == 0 and appel["end"] == round(0.4 * probe(video_synthetique).fps_nominal)
    assert appel["modele_balle"] == "aucun" and appel["pose"] is False

    _, corps, _ = requete(f"{base}/api/analyses")
    assert [a["id"] for a in json.loads(corps)] == [ident]

    # Lecture vidéo par plages (avance rapide dans le lecteur)
    statut, corps, entetes = requete(
        f"{base}/fichiers/{ident}/annotated.mp4", entetes={"Range": "bytes=10-19"}
    )
    assert statut == 206 and corps == bytes(range(10, 20))
    assert entetes["Content-Range"] == "bytes 10-19/1024"

    assert requete(f"{base}/fichiers/{ident}/..%2F..%2Fvideos%2FMon_match.mp4")[0] == 404
    assert requete(f"{base}/fichiers/{ident}/etat.json")[0] == 200

    assert requete(f"{base}/api/analyses/{ident}", methode="DELETE")[0] == 200
    assert not (studio.analyses / ident).exists()


def test_refus_et_erreurs(serveur, video_synthetique):
    bloquer = threading.Event()
    studio, base = serveur(fausse_analyse([], bloquer))
    (studio.videos / "m.mp4").write_bytes(video_synthetique.read_bytes())

    assert requete(f"{base}/api/videos?nom=notes.txt", b"x")[0] == 400
    assert requete(f"{base}/api/analyses", {"video": "absente.mp4"})[0] == 400
    assert requete(f"{base}/api/analyses", {"video": "m.mp4", "debut_s": 9999})[0] == 400
    assert (
        requete(f"{base}/api/analyses", {"video": "m.mp4", "debut_s": 0.8, "fin_s": 0.2})[0] == 400
    )
    assert requete(f"{base}/api/analyses", {"video": "m.mp4", "debut_s": "abc"})[0] == 400

    _, corps, _ = requete(f"{base}/api/analyses", {"video": "m.mp4"})
    ident = json.loads(corps)["id"]
    assert requete(f"{base}/api/analyses", {"video": "m.mp4"})[0] == 409  # une à la fois
    assert requete(f"{base}/api/analyses/{ident}", methode="DELETE")[0] == 409
    bloquer.set()
    assert attendre_fin(base, ident)["statut"] == "termine"


def test_echec_et_reprise(tmp_path, video_synthetique):
    studio = Studio(tmp_path, analyse=fausse_analyse([]))
    (studio.videos / "m.mp4").write_bytes(video_synthetique.read_bytes())
    studio._analyse = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boum"))
    ident = studio.lancer({"video": "m.mp4"})
    for _ in range(100):
        if studio.etat(ident)["statut"] == "erreur":
            break
        time.sleep(0.02)
    assert "boum" in studio.etat(ident)["message"]

    # Une analyse « en cours » trouvée au démarrage a été interrompue
    (tmp_path / "analyses" / "vieille").mkdir()
    (tmp_path / "analyses" / "vieille" / "etat.json").write_text('{"statut": "en_cours"}')
    relance = Studio(tmp_path, analyse=fausse_analyse([]))
    assert relance.etat("vieille")["statut"] == "erreur"


def test_protections_navigateur(serveur, video_synthetique):
    studio, base = serveur(fausse_analyse([]))
    (studio.videos / "m.mp4").write_bytes(video_synthetique.read_bytes())
    # Requête « simple » d'un autre site : pas d'en-tête X-Studio
    req = urllib.request.Request(f"{base}/api/analyses", data=b'{"video": "m.mp4"}', method="POST")
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req, timeout=10)
    assert exc.value.code == 403
    assert requete(f"{base}/api/videos?nom=a.mp4", b"x", entetes={"X-Studio": "0"})[0] == 403
    # Rebinding DNS : nom d'hôte étranger
    assert requete(f"{base}/api/videos", entetes={"Host": "attaquant.example"})[0] == 403
    assert list(studio.analyses.iterdir()) == []


def test_robustesse(tmp_path, video_synthetique):
    studio = Studio(tmp_path, analyse=fausse_analyse([]))
    (tmp_path / "etat.json").write_text('{"statut": "secret"}')  # hors de analyses/
    assert studio.etat("..\\") is None and studio.etat("../") is None
    assert studio.resume("..") is None
    (tmp_path / "analyses" / "abime").mkdir()
    (tmp_path / "analyses" / "abime" / "etat.json").write_text("{pas du json")
    Studio(tmp_path, analyse=fausse_analyse([]))  # démarre quand même
    with pytest.raises(ValueError, match="vide"):
        studio.recevoir_video("a.mp4", None, 0)
