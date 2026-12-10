# Débit vidéo et suivi de balle

> Mesure exploratoire du 10/12/2026 : jusqu'où peut-on compresser la vidéo d'un match avant que
> le suivi de balle se dégrade ? Le résultat fixe le coût de stockage côté téléphone.

## Résultat

Sur des images TenniSet (720p, 25 i/s), le suivi de balle reste stable jusqu'à **~1 Mb/s**. Il
décroche nettement **sous 600 kb/s**. Transposé en 1080p60 à nombre de bits par pixel égal,
cela donne une cible provisoire de **5 à 8 Mb/s**, soit **3,5 à 5,5 Go pour 1 h 30 de match**
(contre ~10 Go aux réglages natifs d'un iPhone en 1080p60 HEVC).

| Débit (720p25) | Bits/pixel | Équivalent 1080p60 | F1 à 4 px | F1 à 10 px | Rappel à 4 px | Trous longs |
|---|---|---|---|---|---|---|
| 1 500 kb/s | 0,065 | ~8 Mb/s (~5,5 Go / 1 h 30) | 0,957 | 0,972 | 0,960 | 1,0 % |
| 1 000 kb/s | 0,043 | ~5,4 Mb/s (~3,6 Go) | 0,936 | 0,945 | 0,925 | 3,6 % |
| 600 kb/s | 0,026 | ~3,2 Mb/s | 0,885 | 0,921 | 0,858 | 6,5 % |
| 350 kb/s | 0,015 | ~1,9 Mb/s | 0,839 | 0,894 | 0,794 | 8,9 % |
| 200 kb/s | 0,009 | ~1,1 Mb/s | 0,582 | 0,683 | 0,491 | 27,4 % |

Agrégat sur 3 échanges et 1 238 frames où la balle est visible. Les seuils de 4 et 10 px à 1080p
sont mis à l'échelle (2,7 et 6,7 px en 720p, cf. [evaluation.md](evaluation.md)).

- La perte vient surtout du **rappel** : la balle disparaît pendant des séquences entières
  (trous longs). La précision baisse peu.
- **Le seuil dépend de la scène.** À 1 Mb/s, V006 tient encore (F1 0,97 à 4 px), alors que V010
  décroche déjà (0,89, 8,5 % de trous longs).
- L'équivalent 1080p60 est **prudent** : à résolution et cadence plus élevées, l'encodeur
  compresse mieux, donc le même nombre de bits par pixel donne une meilleure image.

## Méthode

1. **Clips** : les trois plus longs échanges annotés de V006 (P00000037, frames 65925-66448),
   V008 (P00000228, 19401-19888) et V010 (P00000675, 32581-33155). Chaque clip est extrait sans
   perte (`libx264 -qp 0`).
2. **Réencodage** de chaque clip avec `libx264 -preset medium -b:v <débit> -maxrate 1,5×débit
   -bufsize 2×débit`, à 1 500, 1 000, 600, 350 et 200 kb/s.
3. **Suivi de balle** sur toutes les versions : `tennisvision ball track <clip> --device cpu`
   (modèle `wasb_tennis`, seuil 0,5, sans `--court`). Environ 2 min 30 par clip sur CPU.
4. **Comparaison** : le `ball.csv` de la version sans perte sert de vérité terrain, dans un dossier
   au format du jeu amateur (`splits.json` avec les trois clips en `test`, `match.json` avec
   `image_size = [1280, 720]`). Puis, pour chaque débit :
   `tennisvision eval --dataset amateur --gt-dir <ref> --predictions <débit> --split test`.

## Limites

- **Cohérence, pas justesse.** Aucune vérité balle n'existe sur ces vidéos. On mesure l'écart
  à la sortie du modèle sur la vidéo d'origine, pas l'écart à la position réelle de la balle.
- **La source est déjà compressée** (H.264 ~2,5 Mb/s, soit 0,108 bit/pixel). La « référence » est
  donc déjà dégradée, et le test ne dit rien des débits supérieurs.
- **Ce n'est pas la scène cible.** Ce sont des images de diffusion TV, prises en hauteur, à
  25 i/s. Avec un téléphone au grillage, à 60 i/s, la balle sur le court du fond sera plus petite,
  donc probablement plus fragile à la compression.
- **L'encodeur n'est pas celui d'un téléphone.** x264 logiciel ici. Le HEVC d'un téléphone est
  plus efficace, mais son encodeur matériel l'est moins que x264 `medium`.
- **L'échantillon est petit** : 3 clips.

## À refaire

Il faudra refaire la mesure sur les vidéos amateur du Lot 2, avec la vraie vérité balle
(`ball.csv` de niveau 3), en encodant avec l'encodeur du téléphone ou du navigateur
(`MediaRecorder`, `videoBitsPerSecond`). C'est cette mesure qui fixera le débit retenu par
l'application.
