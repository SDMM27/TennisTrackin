# Court, joueurs et pose (Lot 5)

Code : `src/tennisvision/court/` (calibration) et `src/tennisvision/joueurs/` (sélection,
identité, pose, minimap). Contrats des sorties : `docs/contracts.md` (`court.json`,
`players.csv`, `match.json` → `court_corners`). Mesures : `reports/lot5/README.md`.

## Commandes

```bash
# Tout le pipeline : court.json et players.csv s'ajoutent aux sorties d'analyze
tennisvision analyze match.mp4 --match match.json
#   --no-court        ni calibration, ni joueurs (comportement d'avant le Lot 5)
#   --no-pose         joueurs sans pose (plus rapide)
#   --events e.json   jeux (game/set/point) : changements de côté pour l'identité
#   --p1-side loin    P1 est le joueur loin au début de la vidéo (défaut : proche)
#   --swap-players    échange P1 et P2 sur tout le match (correction)
#   --court-step 0.4  pas des contrôles de dérive, en s (défaut 5 ; vidéo TV : 0,4)

# Court seul (code retour 3 si rien de fiable et pas de coins manuels)
tennisvision court calibrate match.mp4 -o court.json [--match match.json] [--manual]

# Pose : modèle à récupérer une fois
tennisvision models pull yolo11n_pose
```

## Calibration du court

1. **Image de fond** : médiane de 40 frames réparties sur l'intervalle ; les joueurs, qui
   bougent, disparaissent. Si le fond est flou (la vue a changé pendant l'intervalle), quelques
   frames sont calibrées seules.
2. **Lignes** : pixels nettement plus clairs que leur voisinage (chapeau haut-de-forme) et peu
   saturés ; petits amas retirés ; segments de Hough regroupés en droites « horizontales »
   (lignes de fond et de service) et « verticales » (couloirs, ligne médiane).
3. **Hypothèses** : 2 horizontales × 2 verticales détectées, associées à toutes les paires de
   lignes du modèle ITF de même famille, donnent chacune une homographie. Score : longueur
   (en px) des lignes du modèle qui tombent sur des pixels de ligne, moins la moitié de celle
   qui tombe à côté. Les courts retournés, non convexes, écrasés ou vus de devant sont écartés.
4. **Affinage** des 6 meilleures : chaque ligne du modèle (médiane comprise) est réajustée sur
   les pixels d'une bande autour de sa projection, puis l'homographie est réestimée (moindres
   carrés robustes), en resserrant la bande trois fois.
5. **Confiance** : part des points des lignes du modèle visibles qui tombent sur une ligne.
   Fiable à partir de 0,75 (mesuré sur TenniSet : vraies calibrations ≥ 0,9, fausses ≈ 0,56).
6. **Dérive** : tous les `--court-step` secondes, la frame est contrôlée contre les
   calibrations connues. Un contrôle raté déclenche d'abord un **réaffinage** de la dernière
   calibration sur cette frame (petit glissement du téléphone, panoramique TV) ; si cela ne
   suffit pas, deux contrôles ratés d'affilée déclenchent une recalibration complète ; un raté
   isolé (joueur devant une ligne) est ignoré. Chaque calibration donne un segment de
   `court.json` ; une vue sans court (gros plan) n'a pas de segment.
7. **Repli manuel** : si rien n'est fiable, les 4 coins de `match.json` → `court_corners`
   (rectangle de simple ou de double) sont utilisés et affinés sur les lignes (source `user`).
   Sans coins, aucun `court.json` n'est écrit et le message demande de les placer.

## Sélection des 2 joueurs

Point au sol d'une personne : milieu du bas de sa boîte (milieu des chevilles quand la pose est
sûre), projeté sur le court. Candidats : pieds dans le court étendu (4 m derrière les fonds, 2 m
au-delà des couloirs). Par demi-court et par frame, le suivi retenu maximise présence + mobilité
− 0,5 × distance (m) à la zone de jeu (simple prolongé de 3 m derrière le fond) : juges de
ligne et ramasseurs, immobiles ou au bord, perdent face aux joueurs.

## Identité P1 / P2

Les lignes retenues sont découpées en tronçons (suivis inchangés des deux côtés, pas de trou de
plus de 1 s). Par tronçon, une seule décision : le joueur proche est-il celui du premier
tronçon ?

- avec `--events` : parité du nombre de **changements de côté** avant le tronçon (après chaque
  jeu impair de la manche, dernier compris ; tous les 6 points d'un jeu décisif, jeu de rang
  13) ; c'est la logique prioritaire ;
- sinon : **apparence** (histogramme teinte-saturation du torse, toutes les 5 frames),
  comparée aux prototypes des deux joueurs.

P1 est le joueur proche au début (`--p1-side loin` pour l'inverse), `--swap-players` corrige
tout le match. `summary.json` → `joueurs.desaccords_apparence` compte les tronçons où
l'apparence contredit les changements de côté (signal d'un jeu manquant ou d'une erreur).

## Pose et latéralité

17 points clés COCO (YOLO11 nano pose, AGPL-3.0 comme YOLO11 : ADR-005) estimés seulement sur
les 2 recadrages des joueurs retenus, à chaque frame. La latéralité est lue dans `match.json`
(`players[].handedness`) ; son estimation automatique (bras qui frappe au service) attend la
détection des services (Lot 6) et n'est pas faite.

## Minimap

En haut à droite de `annotated.mp4` : court vu de dessus et position au sol de P1 et P2. La
balle n'y figure pas : sa projection au sol ne vaut qu'au rebond (ADR-006).

## Limites

- La caméra doit voir les lignes : sur terre battue mal tracée, de nuit ou derrière un grillage
  serré, la confiance baisse et le repli manuel prend le relais.
- La recherche d'hypothèses suppose une caméra derrière le fond de court (ligne de fond proche
  plus longue que la lointaine dans l'image), conformément au guide de tournage.
- Les changements de côté supposent que tous les jeux d'une manche sont annotés depuis son
  début ; sans événements, l'identité repose sur l'apparence (deux joueurs habillés pareil :
  corriger avec `--swap-players` ou fournir les jeux).
