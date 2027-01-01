# Carnet d'explications — préparation de la soutenance

Projet « Restaurer le patrimoine par inpainting » — KORCHI Aya, BELBIAD Meryem Marjana, AZOUGAGH Younes.
Ce carnet est mis à jour après chaque étape. Pour chaque étape, il présente :
ce qui a été fait, pourquoi, les notions clés, les résultats et 3 questions probables du jury.

**Rappel de l'objectif :** à partir d'une photo de zellige abîmée, proposer **plusieurs** complétions
cohérentes de la zone manquante. On compare trois méthodes : OpenCV (simple), GAN, VQ-VAE + PixelCNN.

---

## 1) Données

### Ce qu'on a fait
- On a utilisé le dataset Kaggle **Moroccan Zellige** (`anassiguedmi/moroccan-zellige`) : 1 560 images de 256×256 pixels.
- On a gardé seulement les **983 images « true »**, c'est-à-dire les vrais zelliges.
- On a **redimensionné** les images en **128×128** pixels.
- On a gardé le **découpage d'origine** : **697** images pour l'entraînement, **143** pour la validation et **143** pour le test.
- Le tout est enregistré dans un fichier `zellige_128.npz` (notebook 01).

### Pourquoi
- **Seulement les « true » :** le dataset contient aussi des images « false », qui ne sont pas des zelliges
  (autres motifs, objets, imitations). Notre but est de restaurer des zelliges. Si le modèle apprenait aussi
  sur des images qui n'en sont pas, il risquerait de compléter un trou avec un motif qui n'a rien à voir.
- **128×128 :** on doit tout faire tourner sur Kaggle/Colab avec au maximum 12 Go de mémoire graphique.
  Une image de 128×128 contient 4 fois moins de pixels qu'une image de 256×256 : l'entraînement est plus rapide
  et consomme moins de mémoire. C'est un compromis : on perd un peu de détail fin.
- **Découpage d'origine :** il est fourni avec le dataset, donc reproductible. Surtout, il garantit que les images
  de test ne sont **jamais vues** pendant l'entraînement.

### Notions clés
- **Entraînement / validation / test :**
  - *Entraînement :* les images sur lesquelles le modèle apprend.
  - *Validation :* les images qui servent à régler le modèle pendant le travail (choisir les réglages, savoir quand arrêter).
  - *Test :* les images gardées « sous clé », utilisées une seule fois à la fin pour la note finale. C'est comme un examen
    dont on ne connaît pas les questions à l'avance.
- **Sur-apprentissage :** le modèle apprend « par cœur » les images d'entraînement et se trompe sur les nouvelles.
  Avec seulement 697 images, c'est un vrai risque.
- **Licence ODbL / DbCL :** deux licences libres d'Open Data Commons. L'ODbL couvre la base de données
  (l'ensemble organisé). La DbCL couvre le contenu (les images). Elles autorisent l'usage si on cite la source.

### Licence et réserve
- Le dataset est sous **ODbL 1.0** pour la base et **DbCL 1.0** pour le contenu.
- **Réserve :** les images semblent venir du web, car on voit des filigranes. La personne qui a publié le dataset
  n'a probablement pas pris toutes ces photos elle-même. On ne peut donc pas garantir les droits sur chaque image.
- **Ce que j'ai fait :** je ne redistribue pas les images dans mon dépôt Git. Chacun les télécharge depuis Kaggle,
  et je cite la source. Les détails sont dans `docs/licences.md`.

### Résultats / constats
- 983 images utilisables (697 / 143 / 143), toutes converties en couleur RGB, en 128×128.
- Limites observées : **filigranes** sur certaines images, petit volume de données, détails fins perdus en 128×128.

### Questions probables du jury
1. **« Pourquoi ne pas avoir gardé toutes les images, y compris les "false" ? »**
   Parce qu'elles ne sont pas des zelliges. Le modèle doit apprendre les règles propres aux zelliges :
   symétries, motifs géométriques, palette de couleurs. Mélanger d'autres images brouillerait cet apprentissage
   et pourrait produire des complétions incohérentes.
2. **« 128×128, ce n'est pas trop petit pour du patrimoine ? »**
   Si, c'est une limite assumée. Elle est imposée par la contrainte de 12 Go de mémoire graphique et par le temps
   d'entraînement disponible sur Kaggle. Le but du projet est de **comparer** des méthodes dans les mêmes conditions,
   pas de produire une restauration en haute définition. Monter en résolution est une piste d'amélioration.
3. **« Avez-vous le droit d'utiliser ces images ? »**
   Le dataset est publié sous licences ODbL/DbCL, qui autorisent l'usage avec citation. J'ai cependant noté une réserve :
   les filigranes montrent que certaines photos viennent du web, donc leurs droits individuels ne sont pas garantis.
   C'est pourquoi je ne redistribue pas les images. Je les utilise dans un cadre pédagogique, en citant la source.

---

## 2) Masques

### Ce qu'on a fait
- Un **masque** est une image noir et blanc de la même taille que la photo : **1 = pixel effacé** (le trou), 0 = pixel connu.
- On a créé **3 types** de masques :
  - **central :** un carré au milieu de l'image ;
  - **carré :** un carré placé au hasard ;
  - **irrégulier :** des traits épais dessinés au hasard, qui imitent des fissures ou des éclats.
- On a utilisé **3 tailles** de trou : **10 %, 20 % et 40 %** de l'image.
- Cela donne 3 × 3 = **9 configurations de test**, appliquées aux 143 images de test.
- Les masques de test sont **fixes** : ils sont générés avec une graine aléatoire fixée (**2026**) et enregistrés
  dans `masques_test_128.npz`.
- Pour l'entraînement, on tire un masque **différent à chaque fois** : type au hasard, taille entre 5 et 45 %
  (fonction `masque_aleatoire` dans `src/masks.py`).

### Pourquoi
- **Des masques artificiels :** pour mesurer la qualité d'une restauration, il faut connaître la « bonne réponse ».
  Sur une vraie photo abîmée, on ne sait pas ce qu'il y avait sous la partie détruite. En effaçant nous-mêmes une zone
  d'une image intacte, on garde l'original pour comparer. Cela permet aussi de choisir exactement la forme et la taille du trou.
- **Trois types :** ils représentent des situations différentes. Le carré central est le cas le plus dur (loin des bords,
  peu de contexte). Le carré au hasard vérifie que la méthode marche partout. Le masque irrégulier ressemble davantage
  à de vrais dégâts.
- **Trois tailles :** le guide demande d'étudier l'**effet de la taille du trou**. Plus le trou est grand, plus il faut « inventer ».
- **Masques de test fixes :** toutes les méthodes (OpenCV, GAN, VQ-VAE) sont évaluées sur **exactement les mêmes trous**.
  C'est une comparaison équitable, comme donner le même examen à tous les élèves. Si on tirait de nouveaux masques à chaque fois,
  une différence de score pourrait venir du hasard des masques et non de la méthode.

### Notions clés
- **Graine aléatoire (seed) :** un nombre qui fixe le point de départ du générateur de hasard. Avec la même graine,
  on obtient toujours la même suite de nombres « au hasard ». Le résultat est donc **reproductible**.
- **Inpainting :** remplir la zone manquante d'une image de manière crédible.
- **Varier les masques à l'entraînement :** si le modèle ne voyait qu'un carré central de 20 %, il ne saurait rien faire d'autre.
  En variant forme et taille, on l'oblige à savoir gérer n'importe quel trou (y compris celui que l'utilisateur dessinera dans la démo).

### Résultats / constats
- Les surfaces obtenues sont bien proches de celles visées (≈ 10 %, 20 %, 40 %).
  Le masque irrégulier dépasse un peu, car on ajoute des traits jusqu'à atteindre au moins la surface voulue.

### Questions probables du jury
1. **« Vos masques artificiels sont-ils réalistes ? »**
   Pas totalement, et c'est une limite. Les vrais dégâts (usure, éclats, taches, mortier) ont des formes et des couleurs
   variées. Mais les masques artificiels sont indispensables pour **mesurer** la qualité, puisqu'on connaît l'original.
   Le masque irrégulier est un compromis qui se rapproche de fissures réelles.
2. **« Pourquoi fixer la graine des masques de test ? »**
   Pour que toutes les méthodes soient évaluées sur exactement les mêmes trous, et que n'importe qui puisse refaire
   l'expérience et retrouver mes chiffres. C'est la reproductibilité.
3. **« Pourquoi 10, 20 et 40 % ? »**
   Ce sont trois niveaux faciles à interpréter : petit, moyen et grand dégât. 40 % est déjà très difficile : presque la moitié
   de l'image est à inventer. Cela suffit pour voir comment chaque méthode se dégrade quand le trou grandit.
   À l'entraînement, on couvre toute la plage de 5 à 45 % pour que le modèle soit à l'aise entre ces valeurs.

---

## 3) Baseline OpenCV (Telea et Navier-Stokes)

### Ce qu'on a fait
- On a testé deux méthodes **classiques**, sans apprentissage, fournies par OpenCV : **Telea** et **Navier-Stokes (NS)**.
- On les a appliquées aux 143 images de test × 9 configurations de masques.
- On a mesuré le **PSNR dans le trou**, le **SSIM** sur l'image entière et le **temps** de calcul (notebook 02).
- Résultats dans `results/resultats_baseline.csv` ; figures `results/baseline_psnr_taille.png` et `results/baseline_exemples.png`.

### Pourquoi
- Une **baseline** (méthode de référence) sert de point de comparaison. Si un modèle d'apprentissage profond,
  long à entraîner, ne fait pas mieux qu'une méthode simple et instantanée, il n'a pas d'intérêt.
- Elle montre aussi concrètement **ce qui manque** aux méthodes simples, ce qui justifie la suite du projet.

### Notions clés
- **Principe de Telea :** l'algorithme remplit le trou **du bord vers le centre**, couche par couche, comme une tache d'encre
  qui s'étale à l'envers. Chaque pixel manquant reçoit une moyenne pondérée des pixels connus voisins, en suivant la direction
  des contours. Il **prolonge** ce qui est autour, mais **n'invente pas** de motif.
- **Navier-Stokes :** même idée, inspirée de l'écoulement des fluides ; il prolonge les lignes de contour dans le trou.
  En pratique, il donne ici des résultats quasi identiques à Telea.
- **PSNR (rapport signal sur bruit de crête),** en décibels (dB) : mesure l'écart pixel par pixel entre l'image restaurée et l'originale.
  **Plus c'est haut, mieux c'est.** Ici, on le calcule **uniquement sur les pixels du trou**, car c'est là que se trouve la restauration.
  Repères : moins de 20 dB, c'est très différent de l'original ; 30 dB et plus, c'est très proche.
- **SSIM (similarité structurelle),** entre 0 et 1 : compare la **structure** (contrastes, contours, textures) par petites
  fenêtres, plus proche de la perception humaine. 1 = identique. Il est calculé sur **l'image entière**.

### Résultats

PSNR moyen dans le trou (dB), méthode Telea :

| Type de masque | 10 % | 20 % | 40 % |
|---|---|---|---|
| central | 11,85 | 11,60 | 11,63 |
| carré | 12,01 | 11,80 | 11,57 |
| irrégulier | 12,47 | 12,16 | 11,98 |

SSIM moyen (image entière), méthode Telea :

| Type de masque | 10 % | 20 % | 40 % |
|---|---|---|---|
| central | 0,909 | 0,809 | 0,608 |
| carré | 0,910 | 0,812 | 0,609 |
| irrégulier | 0,912 | 0,830 | 0,656 |

- NS donne des chiffres quasi identiques (écart inférieur à 0,1 dB).
- Temps : environ **11 ms par image** pour chacune des deux méthodes, sur le processeur (CPU).

### Interprétation
- **PSNR ≈ 12 dB partout :** c'est **très bas**. Dans le trou, l'image restaurée est très différente de l'original.
  Visuellement, Telea produit une zone **floue et lissée**, sans les motifs géométriques du zellige.
- **Le PSNR varie peu avec la taille du trou.** Il est calculé seulement dans le trou, comme une note moyenne par pixel manquant.
  Même pour un petit trou, Telea ne retrouve pas le motif. La qualité par pixel est donc déjà mauvaise à 10 % et ne peut guère baisser.
- **Le SSIM chute de 0,91 à 0,61.** Il est calculé sur toute l'image. Plus le trou est grand, plus la part de l'image
  « ratée » est grande, donc plus le score global baisse. Le SSIM mesure à la fois la qualité et la **proportion** abîmée.
- **Les masques irréguliers sont un peu plus faciles :** chaque pixel manquant est proche d'un pixel connu (traits fins),
  alors qu'au centre d'un grand carré, l'information la plus proche est loin.

### Limites du PSNR et du SSIM
- **Ils récompensent le flou.** Une image floue qui ressemble « en moyenne » à l'original peut avoir un meilleur score
  qu'une complétion nette et crédible, mais avec un motif décalé de quelques pixels.
- **Une seule bonne réponse.** Ils comparent à l'original. Or notre objectif est de proposer **plusieurs** complétions
  cohérentes : une proposition différente de l'original mais tout à fait plausible sera pénalisée.
- **Ils ne mesurent pas la diversité** des propositions.
- C'est pourquoi on ajoutera **LPIPS** (une distance qui imite la perception humaine, grâce à un réseau de neurones),
  une mesure de **diversité**, et des **exemples visuels**.

### Pourquoi il faut des modèles appris
- Telea ne fait que **prolonger les bords** : il n'a aucune connaissance de ce qu'est un zellige
  (étoiles, symétries, répétitions, couleurs typiques).
- Un modèle **appris** (GAN, VQ-VAE + PixelCNN) a vu des centaines de zelliges. Il peut **inventer** un motif plausible
  au centre d'un grand trou.
- Telea est **déterministe** : il donne toujours la même réponse. Un modèle **génératif** peut proposer
  **plusieurs** complétions différentes, ce qui est précisément l'objectif du projet (4 propositions dans la démo).

### Questions probables du jury
1. **« 12 dB, c'est bon ou mauvais ? »**
   C'est mauvais : au-delà de 30 dB, on considère une image très fidèle. Mais il faut savoir que le PSNR est mesuré
   **uniquement dans le trou**, ce qui le rend plus sévère que sur l'image entière. Cela confirme ce qu'on voit à l'œil :
   Telea remplit avec un flou sans motif. C'est la référence que les modèles appris doivent battre.
2. **« Pourquoi le PSNR ne baisse presque pas quand le trou grandit, alors que le SSIM chute ? »**
   Parce qu'ils ne mesurent pas la même chose. Le PSNR est une moyenne **par pixel du trou** : Telea est déjà mauvais
   à 10 %, donc la note par pixel reste à peu près la même. Le SSIM est calculé sur **toute l'image** : quand le trou passe
   de 10 % à 40 %, la part ratée de l'image augmente, donc le score global baisse.
3. **« Si le PSNR et le SSIM ont des limites, pourquoi les utiliser ? »**
   Ce sont les mesures standard, faciles à calculer et comparables avec d'autres travaux. Je les complète avec LPIPS,
   plus proche de la perception humaine, avec une mesure de diversité (puisque je veux plusieurs propositions)
   et avec des exemples visuels. Aucune mesure ne suffit à elle seule.

---

## 4) GAN d'inpainting

> Statut : **GAN v1 entraîné** (150 epochs, 18 min, résultats `results/*_v1.*`) et **GAN v2 entraîné**
> (300 epochs, 40 min, résultats `results/*_v2.*`). La v2 est la meilleure version du GAN.

### Ce qu'on a fait
- `src/data.py` : prépare les images pour PyTorch. Il passe les pixels de 0-255 à **-1 / +1**, applique des
  **retournements et rotations** (entraînement seulement) et associe à chaque image un **nouveau masque aléatoire** à chaque passage.
- `src/models/gan.py` : deux réseaux.
  - **Générateur** (U-Net) : il reçoit l'image trouée, le masque et une image de **bruit**, puis dessine le contenu du trou.
  - **Discriminateur** (PatchGAN) : il regarde une image et juge, zone par zone, si elle est « vraie » ou « fabriquée ».
- `configs/gan.yaml` : tous les réglages (taille 128, batch 32, 150 epochs, Adam lr 0,0002, poids L1 = 100, poids adverse = 1, graine 42).
- `src/train_gan.py` : la boucle d'entraînement. Toutes les 10 epochs, le script mesure PSNR/SSIM sur la validation avec un masque fixe,
  garde le meilleur modèle, enregistre l'historique des pertes et le **pic de mémoire GPU**.
- `notebooks/03_gan.ipynb` : entraînement sur Kaggle, courbes, évaluation sur les **mêmes 143 images × 9 masques** que la baseline,
  mesure de diversité (4 propositions par image) et figures.

### Principe du GAN (sans jargon)
Un GAN, c'est un **duel entre deux réseaux** :
- le **générateur** est un faussaire : il remplit le trou ;
- le **discriminateur** est un expert : il essaie de repérer les images retouchées.

À chaque tour, l'expert s'améliore pour démasquer le faussaire, et le faussaire s'améliore pour tromper l'expert.
À la fin, le générateur produit des remplissages assez réalistes pour que l'expert ne fasse plus la différence.

Si l'on ne demandait que « tromper l'expert », le faussaire pourrait inventer n'importe quel joli motif sans rapport avec l'image.
On ajoute donc une deuxième consigne, la **perte L1** : « ressemble à l'original dans le trou ».
Les deux consignes se complètent. La L1 apporte la fidélité (bonnes couleurs, bonne continuité), et le duel apporte la
netteté (des motifs francs au lieu du flou).

### Choix techniques et pourquoi
| Choix | Pourquoi |
|---|---|
| **U-Net** (générateur) | Il réduit l'image pour en comprendre la structure globale, puis la regrandit. Les **connexions de saut** recopient les détails fins des bords, ce qui assure un raccord propre avec les pixels connus. « Compact » : 5,3 millions de paramètres (et 2,8 millions pour le discriminateur), ce qui tient largement dans 12 Go. |
| **5 canaux en entrée** | Image trouée (3 couleurs) + **masque** (pour savoir *où* inventer) + **bruit** (pour pouvoir donner *plusieurs* réponses différentes). |
| **Sortie tanh, images en [-1, 1]** | tanh donne des valeurs entre -1 et 1 ; on met les images à la même échelle. |
| **Composition finale** | On garde les pixels connus tels quels et on ne prend le résultat du générateur **que dans le trou**. Le réseau ne peut pas abîmer ce qui était intact. |
| **PatchGAN** (discriminateur) | Au lieu d'une seule note pour toute l'image, il donne une note pour chaque zone (grille 14×14). Il juge ainsi la **texture locale** (les motifs du zellige), ce qui est exactement ce qu'on veut rendre réaliste. Il reçoit aussi le masque pour savoir où regarder. |
| **Normalisation spectrale** | Elle empêche le discriminateur de devenir trop sévère trop vite. Sinon, le générateur ne reçoit plus de signal utile et l'entraînement s'effondre. C'est un « frein » qui stabilise le duel. |
| **Perte hinge** | Une manière de noter le duel : on ne punit que les erreurs franches. Elle est stable et couramment associée à la normalisation spectrale. |
| **L1 × 100, adverse × 1** | La fidélité est prioritaire (réglage classique du modèle pix2pix) ; le duel ajoute la netteté. La L1 est calculée **dans le trou seulement**. |
| **Adam, lr 0,0002, betas 0,5 / 0,999** | Réglages standards pour les GAN ; un beta1 bas rend l'optimiseur plus réactif dans le duel. |
| **Augmentation** (retournements, rotations de 90°) | Les zelliges sont souvent symétriques : une rotation donne une nouvelle image tout aussi valable. On multiplie ainsi artificiellement les 697 images, ce qui limite le sur-apprentissage. Seulement sur l'entraînement, pour garder une évaluation honnête. |
| **Masque aléatoire neuf à chaque passage** | Le modèle voit des milliers de trous différents (forme et taille 5-45 %). Il apprend à gérer n'importe quel trou, y compris celui dessiné dans la démo. |
| **Évaluation avec masque et bruit fixes** | Pour que les mesures d'une epoch à l'autre soient comparables : seul le modèle change. |
| **Mémoire GPU mesurée** | Pour vérifier la contrainte du guide (12 Go max), avec `torch.cuda.max_memory_allocated`. |

### Notions clés
- **Epoch :** un passage complet sur les 697 images d'entraînement. 150 epochs = le modèle voit chaque image 150 fois
  (avec à chaque fois une rotation et un trou différents).
- **Batch :** le nombre d'images traitées ensemble (32) avant de corriger le réseau.
- **Perte (loss) :** un nombre qui dit « à quel point le réseau se trompe ». L'entraînement consiste à le faire baisser.
- **Effondrement de modes (mode collapse) :** risque connu des GAN. Le générateur apprend à **ignorer le bruit** et donne
  toujours la même réponse. C'est pour le détecter qu'on mesure la diversité (cellule 5) : un score proche de 0 signale ce problème.
- **Diversité :** on génère 4 propositions avec 4 bruits différents et on mesure de combien elles diffèrent entre elles dans le trou
  (en niveaux de 0 à 255).

### Résultats (GAN v1)
Fichiers : `results/resultats_gan_v1.csv`, `resultats_gan_diversite_v1.csv`, `historique_gan_v1.csv`,
`memoire_gpu_gan_v1.json`, `gan_courbes_v1.png`, `gan_exemples_v1.png`, `gan_propositions_v1.png`.
Même protocole que la baseline : 143 images de test × 9 masques fixes, bruit fixe (graine 0).

**PSNR dans le trou (dB) : GAN contre Telea**

| Masque | 10 % | 20 % | 40 % |
|---|---|---|---|
| central | 12,32 (Telea 11,85, **+0,47**) | 12,06 (11,60, **+0,47**) | 12,02 (11,63, **+0,39**) |
| carré | 12,48 (12,01, **+0,47**) | 12,24 (11,80, **+0,44**) | 12,07 (11,57, **+0,50**) |
| irrégulier | 12,85 (12,47, **+0,37**) | 12,71 (12,16, **+0,55**) | 12,59 (11,98, **+0,61**) |

→ Le GAN gagne sur **les 9 configurations**, en moyenne **+0,47 dB** (de +0,37 à +0,61 dB).

**SSIM (image entière) : GAN contre Telea**

| Masque | 10 % | 20 % | 40 % |
|---|---|---|---|
| central | 0,914 (0,909) | 0,817 (0,809) | 0,619 (0,608) |
| carré | 0,915 (0,910) | 0,819 (0,812) | 0,619 (0,609) |
| irrégulier | 0,917 (0,912) | 0,840 (0,830) | 0,673 (0,656) |

→ Légèrement meilleur partout (+0,005 à +0,017). Le gain grandit avec la taille du trou.

**Diversité des 4 propositions** (écart moyen dans le trou, échelle 0-255)

| Masque | 10 % | 20 % | 40 % |
|---|---|---|---|
| central | 9,7 | 9,5 | 8,0 |
| carré | 8,8 | 8,0 | 7,5 |
| irrégulier | 7,1 | 7,0 | 7,1 |

→ Entre **7 et 10 sur 255**, soit environ 3 à 4 % de la plage des couleurs. Pour comparer : l'erreur L1 finale
(0,385 sur l'échelle [-1, 1]) correspond à environ **49 sur 255**. Les propositions diffèrent donc environ
**5 fois moins entre elles qu'elles ne diffèrent de l'original**.

**Coût**
- Temps : **1,9 ms par image** sur GPU (contre environ 11 ms pour Telea sur CPU).
- Mémoire : pic de **2,03 Go**, bien sous la limite de 12 Go.
- Entraînement : **18 min** pour 150 epochs.

**Entraînement** (`gan_courbes_v1.png`)
- **Meilleur modèle à l'epoch 110** : PSNR de validation de 12,06 dB, SSIM de 0,819.
- La **L1 baisse encore à l'epoch 150** (de 0,487 à 0,385, sans plateau) : le modèle **n'a pas fini d'apprendre**.
- Le **PSNR de validation oscille** entre 11,66 et 12,06 dB, sans tendance nette, alors que le SSIM de validation
  monte régulièrement (de 0,804 à 0,823). L'écart de l'epoch 110 sur ses voisines (environ 0,2 dB) est donc
  en partie dû au hasard.
- Le duel reste équilibré : la perte du discriminateur se stabilise autour de 0,6-0,7 et ne tombe pas à 0.
  Le discriminateur ne « gagne » pas complètement.

### Analyse visuelle (`gan_exemples_v1.png`, `gan_propositions_v1.png`)
- ✅ **Texture et couleurs justes** : le GAN reprend la palette de l'image (beige, bleu-gris, brun). Telea, lui, étire
  les couleurs des bords en rayons flous.
- ❌ **Motif en quadrillage** : le trou est rempli d'un grain fin et régulier, une sorte de « bruit de zellige ».
  On ne voit **aucune étoile**, aucune ligne qui continue, aucune forme géométrique.
- ❌ **Mauvais raccord aux bords** : un cadre clair et flou marque nettement la limite du trou, surtout à 40 %.
  Les lignes qui arrivent au bord du trou ne se prolongent pas à l'intérieur.
- ❌ **4 propositions presque identiques** : même texture, mêmes couleurs, avec seulement de petites variations de grain.
  Le générateur **ignore en grande partie le bruit** : c'est l'effondrement de modes annoncé plus haut.

### Interprétation
- **Le GAN fait mieux que Telea, mais de peu.** Il a appris « de quoi est fait » un zellige (couleurs, grain), mais pas
  **comment il est construit** (étoiles, symétries, lignes continues). Les motifs du zellige sont grands par rapport
  au trou et obéissent à une géométrie globale, qu'un petit U-Net entraîné 18 min sur 697 images ne capte pas.
- **Pourquoi le PSNR reste bas (≈ 12 dB), même pour une complétion plausible.** Le PSNR compare chaque pixel à celui
  de l'original, au même endroit. Imaginons un modèle qui dessinerait une étoile parfaite, mais **décalée** de
  quelques pixels : là où l'original a une ligne blanche, il a du brun, et inversement. Sur un zellige très contrasté
  (lignes beige clair sur fond brun foncé ou noir), chaque pixel décalé coûte une erreur énorme, de l'ordre de 150 à 200
  sur 255. Cette étoile serait donc **plus pénalisée** qu'une bouillie grise moyenne, qui reste « à mi-chemin » de tout.
  Le PSNR récompense la **prudence** (la moyenne), pas la **plausibilité**. C'est aussi pour cela que la L1 pousse
  le GAN vers un grain moyen sans forme franche.
- **Ce que cela implique :** les écarts de PSNR entre méthodes resteront faibles. Il faut ajouter **LPIPS** (perception)
  et s'appuyer sur les **exemples visuels** pour juger la plausibilité.
- **Diversité faible :** c'est la limite principale vis-à-vis de l'objectif (proposer 4 complétions différentes).
  Elle motive le **VQ-VAE + PixelCNN**, qui **tire au hasard** chaque morceau de l'image dans une distribution apprise :
  la diversité fait alors partie de la méthode, au lieu de dépendre d'un bruit que le réseau peut ignorer.

### Pistes pour une version v2 (si le temps le permet)
- Entraîner plus longtemps : la L1 n'a pas atteint de plateau.
- Choisir le meilleur modèle sur le SSIM ou LPIPS plutôt que sur le PSNR, qui oscille trop.
- Encourager la diversité : perte de « mode seeking » (pénaliser deux bruits différents qui donnent la même image)
  ou bruit injecté à plusieurs niveaux du U-Net.
- Améliorer le raccord : discriminateur qui juge aussi l'image entière, ou couches d'attention pour aller chercher
  des motifs ailleurs dans l'image.

### Questions probables du jury
1. **« Pourquoi deux pertes (L1 et adverse) et pas une seule ? »**
   Avec seulement la L1, le réseau apprend à produire la **moyenne** de toutes les possibilités, ce qui donne une zone floue
   (comme Telea, en mieux). Avec seulement la perte adverse, il produit des motifs nets mais sans lien avec l'image.
   Ensemble : fidèle **et** net. Le poids 100 pour la L1 vient du modèle de référence pix2pix.
2. **« Vos 4 propositions se ressemblent beaucoup. Pourquoi ? »**
   C'est exact, et je l'ai mesuré : elles ne diffèrent que de 7 à 10 sur 255, soit environ 5 fois moins qu'elles ne diffèrent
   de l'original. Le générateur a appris à **ignorer le bruit**, car la perte L1 le pousse vers une seule réponse « moyenne »,
   la plus sûre. C'est l'effondrement de modes, un défaut bien connu des GAN conditionnels. C'est la raison principale
   du passage au VQ-VAE + PixelCNN, où la diversité vient d'un vrai tirage au hasard.
3. **« Le GAN ne gagne que 0,5 dB. Est-ce que ça valait la peine ? »**
   Le gain est faible mais **systématique** (9 configurations sur 9), et le GAN est plus rapide (1,9 ms contre 11 ms par image),
   pour seulement 2 Go de GPU. Surtout, le PSNR sous-estime l'écart réel : il pénalise fortement un motif net mais décalé,
   et favorise le flou. Visuellement, le GAN reprend la bonne texture et les bonnes couleurs, ce que Telea ne fait pas.
   Mais il ne reconstruit pas encore la géométrie (pas d'étoiles, raccord visible). Je présente donc ce résultat honnêtement,
   comme une amélioration partielle. La L1 encore en baisse à l'epoch 150 montre qu'un entraînement plus long aiderait.

### GAN v2 : ce qu'on change et pourquoi

> Statut : **entraîné sur Kaggle** le 3 décembre 2026 (`notebooks/03b_gan_v2.ipynb`, config `configs/gan_v2.yaml`,
> GPU T4, 40 min). Résultats plus bas, dans « Résultats (GAN v2) ».

La v2 s'attaque aux défauts observés sur la v1. **Une seule architecture change** ; tout le reste (données, masques,
pertes, poids L1 = 100, taux d'apprentissage, graine 42, protocole de test) est identique, pour que la comparaison soit juste.
La v1 n'est pas modifiée : son code, sa config et ses résultats restent valables.

| Changement | Défaut v1 visé | Pourquoi ça devrait aider |
|---|---|---|
| **Blocs résiduels à convolutions dilatées** (dilatations 1, 2, 4, 8) au niveau 16×16 du U-Net | Pas d'étoiles, pas de lignes qui se prolongent, raccord visible | Pour dessiner une étoile au centre d'un grand trou, le réseau doit « voir » les morceaux d'étoiles **de l'autre côté du trou**. Les blocs dilatés agrandissent ce qu'il voit (son champ réceptif) sans réduire encore l'image. |
| **300 epochs** au lieu de 150 | La L1 baissait encore à l'epoch 150 | Le modèle v1 n'avait pas fini d'apprendre. |
| **Sélection du meilleur modèle sur le SSIM** au lieu du PSNR | Le PSNR de validation oscillait de ±0,2 dB sans tendance ; l'epoch 110 était en partie due au hasard | Le SSIM de validation montait régulièrement : c'est un critère plus stable, et plus proche de la perception de la structure. |

#### Notions clés
- **Champ réceptif :** la zone de l'image d'entrée qu'un « neurone » du réseau peut voir. Si elle est plus petite que le trou,
  le centre du trou est rempli « à l'aveugle », sans information venant des bords : c'est ce qui donne le grain uniforme de la v1.
- **Convolution dilatée :** un filtre 3×3 normal regarde 9 pixels voisins collés. Un filtre dilaté de 4 regarde aussi 9 points,
  mais **espacés de 4 pixels**. Il voit donc une zone de 9×9 avec le même nombre de paramètres. En enchaînant des dilatations
  1, 2, 4 et 8, la vue s'élargit très vite.
- **Bloc résiduel :** le bloc calcule une **correction** qu'on ajoute à son entrée (sortie = entrée + correction), au lieu
  de tout recalculer. Au début de l'entraînement, il laisse passer l'information sans l'abîmer, ce qui rend stable l'empilement de plusieurs blocs.
- **Pourquoi au niveau 16×16 :** à ce niveau, chaque case résume un carré de 8×8 pixels de l'image. Une dilatation de 8
  y couvre donc une grande partie de l'image. Plus bas (8×8, 4×4), l'image est trop réduite pour garder la position des motifs.

#### Ce que ça coûte (mesuré sur CPU, batch 32)
- Paramètres du générateur : **10,07 M** au lieu de 5,34 M (+4,72 M, soit ×1,9). Discriminateur inchangé (2,77 M).
- Mémoire des activations du générateur : **1,33 Go** au lieu de 1,12 Go (+210 Mo). Poids + optimiseur Adam : 0,20 Go au lieu de 0,13 Go.
- On peut donc s'attendre à un pic d'environ **2,3 Go** sur GPU (v1 mesurée : 2,03 Go), bien sous la limite de 12 Go.
  La valeur réelle sera relevée dans `memoire_gpu_gan_v2.json`.
- Temps : environ 2 fois plus d'epochs et un réseau un peu plus lourd, donc **environ 40 min** à prévoir (v1 : 18 min).

#### Pourquoi les dilatations 1, 2, 4, 8 (et pas 2, 4, 8, 16)
Le plan initial était 2, 4, 8, 16. **On a retiré 16, parce que sur une carte 16×16, une dilatation de 16 ne voit que le centre.**
- Un filtre 3×3 dilaté de 16 regarde la case du milieu et 8 points placés **à 16 cases** de celle-ci. Or la carte ne mesure
  que 16 cases de large : ces 8 points tombent **toujours en dehors**, dans la bordure remplie de zéros.
- Le filtre ne voit donc que la case centrale. Il se comporte comme une convolution 1×1 (un simple mélange des canaux,
  sans regarder les voisins). Je l'ai vérifié numériquement : ses sorties sont identiques à celles d'une convolution 1×1.
- Ce bloc ne cassait rien, mais il n'apportait pas ce pour quoi on l'avait ajouté : **voir plus loin**.

On l'a remplacé par une dilatation de **1** (un filtre 3×3 normal, qui regarde ses voisins directs) :
- **La vue reste complète.** J'ai mesuré quelles cases de la carte 16×16 influencent la case du centre : avec 1, 2, 4, 8,
  ce sont les **256 cases sur 256**. Les dilatations 2, 4 et 8 suffisent à couvrir toute la carte, donc toute l'image.
- **Les quatre blocs servent à quelque chose.** Le bloc de dilatation 1 regarde les cases juste à côté (détails proches),
  les suivants regardent de plus en plus loin (structure globale). Une série qui commence à 1 évite que le réseau
  « saute » systématiquement les cases voisines.
- **Le coût ne change pas.** La dilatation écarte les points du filtre sans en ajouter : toujours 10,07 M paramètres et la même mémoire.

C'est une leçon utile : un réglage qui paraît logique sur le papier (doubler la dilatation à chaque bloc) doit être
vérifié par rapport à la **taille réelle de la carte** à laquelle il s'applique.

#### Ce que la v2 ne corrige pas
- **La diversité.** Rien dans la v2 n'oblige le générateur à utiliser le bruit, donc les 4 propositions risquent de rester
  presque identiques. C'est un choix délibéré : on change **une chose à la fois** pour savoir ce qui a un effet.
  La diversité est le rôle du VQ-VAE + PixelCNN.

#### Questions probables du jury (v2)
1. **« Pourquoi des convolutions dilatées plutôt qu'un réseau plus profond ? »**
   Réduire encore l'image (8×8, 4×4) fait perdre la position précise des motifs. La dilatation élargit la vue **sans réduire l'image**
   et avec peu de paramètres en plus. C'est une technique standard en inpainting (par exemple dans le modèle de référence d'Iizuka et al., 2017).
2. **« Pourquoi avoir changé trois choses en même temps ? Comment savoir laquelle a aidé ? »**
   Une seule touche le modèle (les blocs dilatés). Les deux autres corrigent la façon d'entraîner : la durée, parce que la v1
   n'avait pas fini d'apprendre, et le critère de choix, parce que le PSNR était trop bruité. Pour isoler l'effet des blocs dilatés,
   il faudrait aussi entraîner une v1 sur 300 epochs. C'est une limite que j'assume, faute de temps de calcul.
3. **« Pourquoi choisir le meilleur modèle sur le SSIM et pas sur le PSNR ? »**
   Sur la v1, le PSNR de validation sautait de ±0,2 dB d'une évaluation à l'autre sans tendance, alors que le SSIM montait
   régulièrement. Choisir sur une mesure aussi bruitée revient en partie à tirer au sort. Le SSIM est plus stable et mesure la structure.

### Résultats (GAN v2)
Fichiers : `results/resultats_gan_v2.csv`, `resultats_gan_diversite_v2.csv`, `historique_gan_v2.csv`,
`memoire_gpu_gan_v2.json`, `comparaison_telea_gan_v1_v2.csv`, `gan_courbes_v2.png`, `gan_exemples_v2.png`,
`gan_comparaison_v1_v2.png`, `gan_propositions_v2.png`.
Même protocole que la baseline et la v1 : 143 images de test × 9 masques fixes, bruit fixe (graine 0).

**PSNR dans le trou (dB) : v2 (gain par rapport à la v1)**

| Masque | 10 % | 20 % | 40 % |
|---|---|---|---|
| central | 12,59 (**+0,27**) | 12,48 (**+0,42**) | 12,41 (**+0,39**) |
| carré | 12,83 (**+0,35**) | 12,69 (**+0,45**) | 12,44 (**+0,36**) |
| irrégulier | 13,20 (**+0,36**) | 12,98 (**+0,27**) | 12,93 (**+0,34**) |

→ La v2 gagne sur **les 9 configurations** : **+0,36 dB** en moyenne sur la v1, **+0,83 dB** sur Telea.

**SSIM (image entière) : v2 (gain par rapport à la v1)**

| Masque | 10 % | 20 % | 40 % |
|---|---|---|---|
| central | 0,925 (+0,011) | 0,843 (+0,026) | 0,666 (**+0,047**) |
| carré | 0,926 (+0,011) | 0,844 (+0,025) | 0,666 (**+0,047**) |
| irrégulier | 0,926 (+0,009) | 0,857 (+0,017) | 0,707 (**+0,035**) |

→ Meilleure sur les 9 configurations, **+0,025** en moyenne. **Le gain grandit avec la taille du trou** : il est
4 fois plus grand à 40 % qu'à 10 %. C'est exactement l'effet attendu des blocs dilatés, qui servent à « voir » loin,
donc surtout utiles quand le trou est grand.

**Diversité des 4 propositions** (échelle 0-255) : v2 (v1 entre parenthèses)

| Masque | 10 % | 20 % | 40 % |
|---|---|---|---|
| central | 10,3 (9,7) | 8,2 (9,5) | 5,9 (8,0) |
| carré | 8,9 (8,8) | 6,5 (8,0) | 5,0 (7,5) |
| irrégulier | 7,4 (7,1) | 6,9 (7,0) | 5,8 (7,1) |

→ Moyenne **7,2** contre 8,1 pour la v1 : la diversité **baisse un peu**, et surtout pour les grands trous (5 à 6 à 40 %).
C'est l'inverse de ce qu'on voudrait : plus le trou est grand, plus il y a de complétions possibles.

**Résumé des moyennes (9 configurations)**

| Méthode | PSNR (dB) | SSIM | Diversité (/255) | Temps / image | Pic mémoire GPU |
|---|---|---|---|---|---|
| Telea | 11,90 | 0,784 | 0 | ≈ 11 ms (CPU) | — |
| GAN v1 | 12,37 | 0,793 | 8,1 | 1,9 ms | 2,03 Go |
| GAN v2 | **12,73** | **0,818** | 7,2 | 2,4 ms | 2,21 Go |

**Coût**
- Pic mémoire GPU : **2,21 Go** (prévu : environ 2,3 Go), très loin de la limite de 12 Go.
- Temps : **2,4 ms par image** (v1 : 1,9 ms), car le générateur a presque 2 fois plus de paramètres (10,07 M).
- Entraînement : **40 min** pour 300 epochs sur un GPU T4 (prévu : environ 40 min).

**Entraînement** (`gan_courbes_v2.png`)
- **Meilleur modèle à l'epoch 290** (SSIM de validation 0,849, PSNR 12,73 dB).
- Le **SSIM de validation monte régulièrement** de 0,803 à 0,849 et ne fait presque plus de progrès après l'epoch 250
  (+0,003 en 50 epochs). Choisir sur le SSIM était donc un bon critère : la courbe est lisse, le choix n'est pas dû au hasard.
- Le **PSNR de validation oscille toujours** (de 12,2 à 12,7 dB entre les epochs 150 et 300), ce qui confirme
  qu'il aurait été un mauvais critère de choix.
- La **L1 baisse encore à l'epoch 300** (de 0,483 à 0,294) : sur les images d'entraînement, le modèle apprend toujours,
  mais cela ne se traduit presque plus sur la validation.
- **Le duel évolue** : la perte du discriminateur remonte de 0,55 (epoch 40) à 1,07, et la perte adverse du générateur
  descend de 1,6 à 1,0. Le générateur trompe de mieux en mieux le discriminateur. Ce n'est pas un effondrement :
  le discriminateur ne tombe ni à 0 (il gagnerait tout) ni à une valeur qui exploserait.

### Analyse visuelle (`gan_comparaison_v1_v2.png`, `gan_propositions_v2.png`)
- ✅ **Fini le grain uniforme.** La v2 dessine de **vraies formes** : des pièces arrondies colorées séparées par des joints clairs,
  comme les tesselles d'un zellige. C'est le progrès le plus visible, et il est net à 20 % et 40 %.
- ✅ **Les grandes zones sont remplies jusqu'au centre**, avec une structure, au lieu du « cadre flou » de la v1.
- ❌ **Ce n'est pas le bon motif.** Sur l'image n° 5 (étoiles brunes et bleu-gris), la v2 dessine un motif
  **générique** de petites pièces arrondies sur fond clair, qui ressemble plus à une mosaïque de galets qu'au motif étoilé
  qui entoure le trou. Elle a appris « à quoi ressemble un zellige en général », pas encore « comment continuer **ce** zellige ».
- ❌ **Raccord encore visible** à 40 % : le fond clair du trou tranche avec le brun foncé autour, et on voit le bord du carré.
- ❌ **4 propositions presque identiques** : mêmes pièces, mêmes positions, seules quelques couleurs changent. L'effondrement de
  modes est toujours là, comme prévu (la v2 ne visait pas la diversité).

### Interprétation
- **Les blocs dilatés ont fait ce qu'on attendait d'eux** : le réseau voit plus loin, donc il **structure** le centre du trou.
  Le gain de SSIM, 4 fois plus grand à 40 % qu'à 10 %, le confirme dans les chiffres.
- **Le PSNR ne bouge que de 0,36 dB**, alors que le changement visuel est énorme. C'est l'illustration parfaite de la limite
  expliquée plus haut : un motif net mais pas exactement à la bonne place est très pénalisé pixel par pixel.
  Il faudra LPIPS pour mesurer ce progrès.
- **Pourquoi la diversité baisse :** plus le générateur devient précis grâce à la L1, plus il converge vers **une seule**
  réponse « sûre ». Rien dans la perte ne récompense le fait de donner des réponses différentes. Le problème vient donc de la
  **méthode** (GAN + L1), pas de l'architecture : c'est l'argument principal pour passer au **VQ-VAE + PixelCNN**.
- **Un entraînement encore plus long n'est pas utile** : le SSIM de validation plafonne depuis l'epoch 250. On garde donc la v2
  comme version finale du GAN pour la comparaison et la démo.

### Questions probables du jury (résultats v2)
1. **« La v2 ne gagne que 0,36 dB de PSNR. Pourquoi dites-vous qu'elle est nettement meilleure ? »**
   Parce que le PSNR compare pixel par pixel et pénalise un motif net décalé plus qu'un flou. Visuellement, la v2 dessine
   de vraies tesselles au lieu d'un grain. Le SSIM, qui mesure la structure, le confirme : +0,047 à 40 % de trou, soit 4 fois
   le gain observé à 10 %. Les deux mesures vont dans le même sens sur les 9 configurations, et LPIPS servira à le vérifier.
2. **« Pourquoi la diversité a-t-elle baissé alors que le modèle est meilleur ? »**
   Le générateur est récompensé pour se rapprocher de l'original (L1) et pour tromper l'expert, jamais pour varier. Plus il
   apprend, plus il s'accroche à une réponse unique, et il ignore donc le bruit encore plus. C'est l'effondrement de modes.
   La v2 ne cherchait pas à le corriger. C'est ce qui justifie la troisième méthode, VQ-VAE + PixelCNN, où chaque proposition
   est un vrai tirage au hasard.
3. **« Le motif généré n'est pas celui de l'image. Est-ce un échec ? »**
   C'est une limite, pas un échec : le modèle produit un zellige **plausible** (formes, joints, couleurs du dataset), mais pas
   la **suite exacte** de celui-ci. Avec 697 images d'entraînement en 128×128, il apprend les règles générales mieux que la
   géométrie précise de chaque motif. Des pistes : plus de données, une résolution plus haute, ou un mécanisme d'attention
   qui irait copier les motifs visibles ailleurs dans l'image.

## 5) VQ-VAE + PixelCNN

> Statut : **entraîné sur Kaggle** le 3 décembre 2026 (`notebooks/04_vqvae_pixelcnn.ipynb`, config `configs/vqvae_pixelcnn.yaml`,
> GPU T4, 2 h 20 au total). Résultats plus bas, dans « Résultats (VQ-VAE + PixelCNN v1) ».

### Pourquoi une troisième méthode
Le GAN v2 dessine des formes plausibles, mais ses 4 propositions sont **presque identiques** (diversité 7,2 sur 255,
et seulement 5 à 6 pour les trous de 40 %). Il a appris à ignorer son bruit. Or l'objectif du projet est de proposer
**plusieurs** complétions. Le VQ-VAE + PixelCNN fonctionne autrement : chaque morceau du trou est **tiré au hasard**
selon des probabilités apprises. La diversité ne dépend plus d'un bruit que le réseau peut ignorer : elle fait partie de la méthode.

### Ce qu'on a fait
- `src/models/vqvae.py` : le **VQ-VAE** (0,83 M paramètres). Un encodeur résume l'image 128×128 en une grille **32×32**,
  chaque case reçoit le numéro du « code » le plus proche dans un **dictionnaire de 512 codes**, puis un décodeur redessine l'image.
- `src/models/pixelcnn.py` : le **PixelCNN conditionnel** (version « gated »). Il prédit, pour une case de la grille,
  la probabilité de chacun des 512 codes.
- `src/train_vqvae.py` : l'entraînement en deux étapes, puis la fonction `completer` qui produit autant de propositions que demandé.
- `configs/vqvae_pixelcnn.yaml` : tous les réglages.
- `notebooks/04_vqvae_pixelcnn.ipynb` : entraînement sur Kaggle, évaluation sur les **mêmes 143 images × 9 masques**,
  4 propositions par image, comparaison avec Telea et le GAN v2, figures.

### Principe (sans jargon)
**Étape 1, le VQ-VAE = un « jeu de tesselles ».** Il apprend un catalogue de 512 petits motifs (les codes). Toute image
est ensuite décrite comme une mosaïque de 32×32 cases, chaque case étant un numéro du catalogue, puis redessinée à partir
de ces numéros. C'est comme décrire un zellige en disant quelle tesselle va à quel endroit.

**Étape 2, le PixelCNN = le « carreleur ».** On lui montre la mosaïque avec un trou. Il remplit les cases manquantes
**une par une**, dans l'ordre de lecture (ligne par ligne, de gauche à droite). Pour chaque case, il regarde les tesselles
déjà posées et les tesselles connues autour du trou, et donne une probabilité pour chacune des 512 tesselles. On **tire au sort**
selon ces probabilités. Recommencer avec un autre tirage donne une autre mosaïque, tout aussi cohérente.

**Complétion d'une image abîmée :**
1. On pré-remplit grossièrement le trou avec Telea (voir plus bas pourquoi).
2. Le VQ-VAE transforme l'image en grille de codes.
3. Les cases du trou (et une case de marge autour) sont effacées puis redessinées par le PixelCNN, par tirage au sort.
4. Le VQ-VAE redessine l'image à partir de la grille complète.
5. On garde les pixels connus d'origine et on ne prend le résultat **que dans le trou**, comme pour le GAN.

### Choix techniques et pourquoi
| Choix | Pourquoi |
|---|---|
| **Grille 32×32** (chaque case = 4×4 pixels) | Assez fine pour garder les lignes nettes du zellige. Une grille 16×16 (cases de 8×8) serait 4 fois plus rapide à remplir, mais la reconstruction serait plus floue. |
| **512 codes de dimension 64** | Valeurs classiques de l'article d'origine (van den Oord et al., 2017), adaptées à un petit dataset. |
| **Dictionnaire mis à jour par moyenne mobile (EMA)** | Chaque code se rapproche de la moyenne des morceaux d'image qui l'ont choisi. C'est plus stable qu'un apprentissage par gradient. |
| **Relance des codes morts** | Certains codes ne sont jamais choisis : ils ne servent à rien. À chaque epoch, ils sont replacés sur des morceaux d'image récents. Le nombre de codes utilisés est suivi dans l'historique. |
| **Beta d'engagement = 0,25** | Pousse l'encodeur à rester proche de ses codes. Valeur de l'article d'origine. |
| **PixelCNN « gated » à deux piles** | Le PixelCNN simple a un **angle mort** : certaines cases déjà posées, en haut à droite, ne sont jamais vues. La version à deux piles (verticale pour les lignes au-dessus, horizontale pour la gauche) corrige ce défaut. |
| **Partie « contexte » non causale** | Un PixelCNN classique ne voit que ce qui est **avant** la case courante, donc il ignore le bas et la droite du trou. On ajoute une branche qui voit **tous les codes connus**, tout autour du trou. Le trou y est marqué par un code spécial « inconnu ». |
| **8 symétries par image** pour le PixelCNN | Comme pour le GAN, les rotations et les miroirs d'un zellige sont des zelliges valables : 697 images donnent 5 576 grilles d'entraînement. |
| **Trous aléatoires de 5 à 45 %** pendant l'entraînement | Mêmes masques que pour le GAN, préparés une fois (banque de 20 000) pour aller plus vite. |
| **Marge d'une case autour du trou** | L'encodeur regarde un peu autour de chaque case. Les codes collés au trou sont donc abîmés par lui et doivent eux aussi être redessinés. |
| **Pré-remplissage par Telea** avant l'encodage | Si le trou est gris, les codes voisins sont faussés par ce gris. Un remplissage grossier mais coloré les abîme moins. |
| **Demi-précision (AMP) sur GPU** | Les calculs se font en 16 bits au lieu de 32 : environ 2 fois plus rapide, surtout pour le tirage case par case. |
| **Choix du meilleur modèle** | VQ-VAE : meilleur PSNR de reconstruction sur la validation. PixelCNN : plus petite perte sur la validation (trou central de 20 %, toujours le même). |

### Notions clés
- **Quantification vectorielle :** remplacer un vecteur par le plus proche d'une liste fixe, comme arrondir un nombre à l'entier le plus proche.
- **Modèle autorégressif :** on produit un élément à la fois, chacun dépendant de ceux déjà produits, comme écrire une phrase mot par mot.
- **Convolution masquée (causalité) :** certains poids du filtre sont forcés à zéro pour que le réseau ne voie jamais la case qu'il doit
  deviner ni celles d'après. Sinon, il « tricherait » à l'entraînement en recopiant la réponse. J'ai vérifié par calcul de gradients
  qu'aucune case future n'est vue.
- **Entropie croisée :** la perte du PixelCNN. Elle est basse quand le réseau donne une forte probabilité au bon code.
  Au départ, elle vaut environ ln(512) ≈ 6,2 (le réseau répond au hasard parmi 512 codes).
- **Température :** règle le tirage. À 1, on suit les probabilités apprises ; plus bas, on choisit plus souvent le code le plus probable
  (moins de diversité) ; plus haut, des choix plus audacieux.

### Ce que ça coûte (prévu)
- Paramètres : VQ-VAE **0,83 M**, PixelCNN **7,0 M**, soit moins que le GAN v2 (10 M pour le générateur).
- Mémoire : quelques Go au plus, bien sous la limite de 12 Go. Elle sera mesurée dans `memoire_gpu_vqvae_v1.json`.
- **Temps de complétion :** c'est le point faible. Le PixelCNN pose les cases **une par une** : un trou de 40 % correspond à environ
  500 cases, donc environ 500 passages dans le réseau, contre 1 seul pour le GAN. Il faut s'attendre à une complétion beaucoup plus lente
  que le GAN (des dizaines de ms par proposition, contre 2,4 ms).
- Durée totale du notebook sur Kaggle : environ **1 h à 1 h 30**.

### Questions probables du jury
1. **« Pourquoi deux réseaux au lieu d'un ? »**
   Le PixelCNN est très lent s'il travaille pixel par pixel : 128 × 128 = 16 384 tirages par image, dans 3 couleurs.
   Le VQ-VAE réduit le problème à une grille de 32 × 32 = 1 024 codes, 16 fois moins de cases, et chaque code représente déjà
   un petit motif cohérent. Le PixelCNN s'occupe alors de la **composition** (quelle tesselle où), et le VQ-VAE des **détails**.
2. **« D'où vient la diversité ? »**
   Du tirage au sort de chaque code selon les probabilités prédites. Contrairement au GAN, le réseau ne peut pas « ignorer »
   le hasard : il ne produit pas une image, il produit des probabilités. Deux tirages différents donnent donc deux complétions différentes.
3. **« Quelles sont les limites de cette méthode ? »**
   Elle est lente, car les cases sont posées une par une. La qualité est plafonnée par la reconstruction du VQ-VAE : il ne peut pas
   redessiner plus fin que ses codes. Et l'ordre de lecture est arbitraire : la partie « contexte » compense en voyant tout le pourtour du trou.

### Résultats (VQ-VAE + PixelCNN v1)
Fichiers : `results/resultats_vqvae_v1.csv`, `resultats_vqvae_diversite_v1.csv`, `historique_vqvae_v1_vqvae.csv`,
`historique_vqvae_v1_pixelcnn.csv`, `memoire_gpu_vqvae_v1.json`, `comparaison_telea_gan_v2_vqvae_v1.csv`,
`vqvae_courbes_v1.png`, `vqvae_reconstructions_v1.png`, `pixelcnn_courbes_v1.png`, `vqvae_exemples_v1.png`, `vqvae_propositions_v1.png`.
Même protocole que les autres méthodes : 143 images de test × 9 masques fixes, 4 propositions par image.
PSNR et SSIM sont calculés sur la proposition 1.

**Étape 1 : le VQ-VAE fonctionne bien**
- Reconstruction sans trou, sur la validation : **PSNR 20,8 dB, SSIM 0,842** (meilleur modèle à l'epoch 290).
- Les **512 codes sont tous utilisés** dès l'epoch 40 : pas de codes morts.
- À l'œil (`vqvae_reconstructions_v1.png`), la géométrie est bien gardée (étoiles, rosaces, joints), avec un léger grain.
- Coût : 7,6 min, 0,37 Go de GPU.

**Étape 2 : le PixelCNN sur-apprend très vite**

| Epoch | Perte entraînement | Perte validation |
|---|---|---|
| 5 | 4,98 | 5,11 |
| **25 (meilleur)** | **4,02** | **4,66** |
| 50 | 3,55 | 4,82 |
| 100 | 3,03 | 5,50 |

→ Après l'epoch 25, la perte d'entraînement continue de baisser, mais celle de validation **remonte**. C'est le signe du
**sur-apprentissage** : le réseau (7 M de paramètres) apprend par cœur les grilles de codes des 697 images. Les 8 symétries
ne suffisent pas, car ce sont toujours les mêmes motifs. Le modèle gardé est celui de l'epoch 25.

→ Même ce meilleur modèle reste **très incertain**. Une perte de 4,66 correspond à environ e^4,66 ≈ **100 codes jugés plausibles
par case**, sur 512. Le tirage au sort choisit donc presque au hasard parmi une centaine de tesselles à chaque case.

**Comparaison sur le test (moyennes des 9 configurations)**

| Méthode | PSNR (dB) | SSIM | Diversité (/255) | Temps / proposition | Pic mémoire GPU |
|---|---|---|---|---|---|
| Telea | 11,90 | 0,784 | 0 | ≈ 11 ms (CPU) | — |
| GAN v2 | **12,73** | **0,818** | 7,2 | **2,4 ms** | 2,21 Go |
| VQ-VAE + PixelCNN v1 | 9,18 | 0,748 | **69,9** | ≈ 850 ms | 3,08 Go |

Détail par configuration (PSNR / SSIM / diversité) :

| Masque | 10 % | 20 % | 40 % |
|---|---|---|---|
| central | 9,29 / 0,893 / 68,0 | 9,18 / 0,783 / 69,7 | 9,01 / 0,561 / 71,1 |
| carré | 9,28 / 0,894 / 68,7 | 9,26 / 0,786 / 69,8 | 8,98 / 0,566 / 71,3 |
| irrégulier | 9,33 / 0,887 / 69,3 | 9,21 / 0,786 / 70,0 | 9,04 / 0,577 / 71,5 |

- **Diversité énorme : 70 sur 255, presque 10 fois celle du GAN.** Et elle augmente un peu avec la taille du trou (68 → 71),
  ce qui est la bonne tendance, à l'inverse du GAN.
- **Mais la qualité est la plus basse des trois méthodes** : 2,7 dB de PSNR en dessous de Telea, et un SSIM inférieur sur les 9 configurations.
- **Temps** : de 160 à 560 ms par proposition pour le trou central, environ 1 100 ms pour les autres formes, soit **350 fois plus lent
  que le GAN**. Pour les trous carrés et irréguliers, le trou n'est pas au même endroit d'une image à l'autre : en traitant 572 images
  ensemble, le programme parcourt presque toutes les cases de la grille. Ce temps est donc un peu surestimé par la façon de calculer,
  mais il reste beaucoup plus lent que le GAN par nature.
- **Mémoire** : 3,08 Go au maximum pendant la complétion, 2,63 Go pendant l'entraînement. La limite de 12 Go est respectée.

### Analyse visuelle (`vqvae_exemples_v1.png`, `vqvae_propositions_v1.png`)
- ✅ **4 propositions vraiment différentes** : les couleurs, la place des pièces et leur taille changent d'une proposition à l'autre.
  C'est l'objectif que le GAN n'atteignait pas.
- ✅ **Les bords des trous irréguliers se raccordent mieux** que pour le GAN : les codes connus tout autour guident les cases voisines.
- ❌ **Le contenu ressemble à un « granito »** (terrazzo) : des éclats colorés sur un fond clair, sans étoiles, sans lignes continues,
  sans géométrie. Chaque case est plausible localement, mais l'ensemble ne forme pas un motif.
- ❌ **Les couleurs ne suivent pas toujours l'image** : on voit du rouge et de l'orange alors que le zellige autour est brun, bleu-gris et vert.

### Interprétation
- **La méthode remplit bien son rôle de générateur de diversité**, mais c'est une diversité **au hasard**, pas une diversité **cohérente**.
  Les propositions diffèrent entre elles autant qu'elles diffèrent de l'original : ce sont des tirages presque indépendants.
- **La cause principale est le PixelCNN, pas le VQ-VAE.** Le VQ-VAE redessine fidèlement des images entières (20,8 dB). Le problème vient
  du « carreleur » : avec 697 images, il n'a pas assez d'exemples pour apprendre les règles de la géométrie du zellige. Il sur-apprend
  dès l'epoch 25 et reste ensuite très hésitant.
- **On retrouve le compromis central du projet** : le GAN est **fidèle mais toujours pareil**, le PixelCNN est **varié mais incohérent**.
  Aucune des deux méthodes n'obtient les deux à la fois.
- **Le PSNR pénalise fortement le tirage** : une tesselle tirée au sort, même plausible, n'est presque jamais celle de l'original.
  LPIPS dira si, à l'œil, ces propositions sont plus ou moins crédibles que le flou de Telea.

### Pistes d'amélioration (v2)
- **Baisser la température** (par exemple 0,7 ou 0,5) : le tirage choisirait plus souvent les codes les plus probables. On s'attend à
  moins de diversité mais à plus de cohérence. **Aucun réentraînement n'est nécessaire** : il suffit de relancer l'évaluation avec les
  modèles déjà entraînés, qui sont dans la sortie du notebook 04 sur Kaggle.
- **Limiter le sur-apprentissage** : un PixelCNN plus petit, du dropout, ou plus de données.
- **Accélérer** : regrouper les images dont le trou est au même endroit, ou traiter chaque image séparément pour ne parcourir que ses propres cases.

### Expérience 04b : effet de la température

> Statut : **terminé** (Kaggle, T4, 1 h 52 : 37 min par température). Fichiers : `results/resultats_vqvae_temperature.csv`,
> `comparaison_vqvae_temperature.csv`, `memoire_gpu_vqvae_temperature.json`, `vqvae_temperature_compromis.png`,
> `vqvae_temperature_propositions.png`. Les propositions (`propositions_vqvae_t10/t07/t05.npz`) restent sur Kaggle.

- **Ce qu'on fait :** on recharge les modèles déjà entraînés (aucun réentraînement) et on refait l'évaluation complète
  avec trois températures : **1,0**, **0,7** et **0,5**.
- **Ce qu'on attend :** quand la température baisse, la diversité devrait diminuer et la cohérence augmenter. On cherche
  la température qui donne le meilleur compromis entre les deux. Le notebook trace ce compromis sur un graphique
  (fidélité en fonction de la diversité), avec Telea et le GAN v2 comme points de repère.
- **Calcul plus rapide (`rapide=True`) :** à chaque case, le réseau ne calcule plus que les images dont le trou contient
  cette case, au lieu des 572 images du lot. Les probabilités sont exactement les mêmes : avec une seule image, les deux
  modes donnent le même résultat (vérifié). Sur un lot, les tirages au sort ne tombent pas dans le même ordre, donc les
  propositions changent un peu, mais les moyennes sont équivalentes. C'est pourquoi la température 1,0 est **refaite** dans
  ce mode : la comparaison entre températures se fait avec la même façon de tirer. Le mode d'origine reste disponible et inchangé.

#### Résultats (moyennes sur les 9 configurations, 143 images de test, 4 propositions)

| Méthode | PSNR trou (dB) | SSIM | Diversité (/255) | Temps / proposition |
|---|---|---|---|---|
| Telea | 11,90 | 0,784 | 0 | 11 ms |
| GAN v2 | **12,73** | **0,818** | 7,2 | 2,4 ms |
| VQ-VAE + PixelCNN, T = 1,0 | 9,17 | 0,748 | **69,9** | 428 ms |
| VQ-VAE + PixelCNN, T = 0,7 | 9,38 | 0,754 | 67,1 | 430 ms |
| VQ-VAE + PixelCNN, T = 0,5 | 9,37 | 0,757 | 62,2 | 429 ms |

Par taille de trou (PSNR / diversité) :

| | 10 % | 20 % | 40 % |
|---|---|---|---|
| T = 1,0 | 9,30 / 68,8 | 9,22 / 69,8 | 9,00 / 71,1 |
| T = 0,7 | 9,56 / 65,2 | 9,37 / 67,4 | 9,19 / 68,6 |
| T = 0,5 | 9,59 / 60,5 | 9,39 / 62,8 | 9,14 / 63,4 |

- **Pic mémoire GPU : 2,76 Go** (572 tirages en parallèle), bien sous la limite de 12 Go.
- **T = 1,0 redonne les chiffres du notebook 04** (PSNR 9,17 contre 9,18, diversité 69,9 dans les deux cas) : le mode `rapide` est
  bien équivalent. Il est aussi **2 fois plus rapide** (428 ms par proposition contre ≈ 850 ms).

#### Analyse visuelle (`vqvae_temperature_propositions.png`, trou central 40 %)
- **T = 1,0** : beaucoup de petits éclats de toutes les couleurs (rouge, orange, bleu) : l'aspect « granito ».
- **T = 0,7** : les taches deviennent **plus grandes** et les couleurs **plus proches de l'image** (brun, noir, crème). Moins d'éclats hors contexte.
- **T = 0,5** : les taches sont encore plus grandes. Une proposition devient presque **une seule plage beige uniforme** : le modèle répète
  le code le plus probable (le joint crème). C'est le risque d'une température trop basse.
- À aucune température on ne voit apparaître la **géométrie** du zellige (étoiles, lignes droites) : la température change la façon de
  tirer au sort, pas ce que le modèle a appris.

#### Interprétation
- Baisser la température donne le compromis attendu : **un peu plus de fidélité** (+0,2 dB, +0,009 de SSIM), **un peu moins de diversité**
  (−11 % de 1,0 à 0,5). Mais l'effet est **petit** : le PixelCNN reste à plus de 3 dB du GAN.
- **T = 0,7 est le meilleur réglage** : même PSNR que 0,5 (9,38 contre 9,37), mais plus de diversité (67 contre 62) et pas de plage uniforme.
  C'est la valeur choisie par défaut dans la démo Gradio.
- Sur le graphique « fidélité contre diversité », les trois températures restent **groupées en bas à droite**, loin du GAN (en haut à gauche) :
  la température déplace le modèle **le long** du compromis, elle ne le fait pas changer de catégorie.
- Conclusion : la limite du PixelCNN vient de **l'apprentissage** (sur-apprentissage, 697 images, aucune vision de la géométrie d'ensemble),
  pas du tirage au sort. Pour aller plus loin, il faudrait réentraîner (modèle plus petit, plus de régularisation, ou plus de données).

#### Questions probables du jury (température)
1. **« Qu'est-ce que la température, concrètement ? »**
   Avant de tirer un code au sort, on divise les scores du réseau par T. Avec T < 1, les codes déjà probables deviennent encore plus probables :
   le tirage est plus « prudent ». Avec T = 1, on tire exactement selon ce que le modèle a appris.
2. **« Pourquoi ne pas prendre T très bas, par exemple 0,1 ? »**
   On perdrait la diversité, qui est la raison d'être de cette méthode, et on voit déjà à T = 0,5 une proposition presque uniforme :
   le modèle répète le code le plus fréquent. De plus, le PSNR ne s'améliore plus entre 0,7 et 0,5.
3. **« Ce test a-t-il demandé un réentraînement ? »**
   Non. On a rechargé les modèles déjà entraînés et seulement changé la façon de tirer. C'est une expérience peu coûteuse (≈ 2 h de GPU)
   qui montre que le problème n'est pas dans le tirage mais dans ce que le modèle a appris.

### Questions probables du jury (résultats VQ-VAE + PixelCNN)
1. **« Votre troisième méthode est moins bonne que Telea en PSNR. Pourquoi la garder ? »**
   Parce qu'elle répond à l'autre moitié de l'objectif : proposer **plusieurs** complétions. Sa diversité est 10 fois celle du GAN.
   Le PSNR compare à une seule bonne réponse : il pénalise chaque tirage qui diffère de l'original, même plausible. Le résultat montre
   honnêtement le compromis entre fidélité et diversité, et c'est une conclusion en soi.
2. **« Comment savez-vous que le PixelCNN sur-apprend ? »**
   Grâce à la courbe de validation : la perte de validation est la plus basse à l'epoch 25 (4,66), puis remonte jusqu'à 5,50,
   alors que la perte d'entraînement continue de baisser (de 4,02 à 3,03). Le réseau devient meilleur sur les images qu'il connaît
   et moins bon sur les nouvelles. J'ai gardé le modèle de l'epoch 25 grâce à la sélection sur la validation.
3. **« Pourquoi les propositions ressemblent-elles à du granito et pas à un zellige ? »**
   Le PixelCNN décide case par case (4×4 pixels). Avec si peu d'exemples, il apprend quelles tesselles vont bien côte à côte,
   mais pas la géométrie d'ensemble, qui s'étend sur des dizaines de cases. De plus, il hésite entre une centaine de codes par case :
   le tirage au sort produit alors des éclats de couleurs variés. Baisser la température est la première piste, et elle ne demande aucun réentraînement.

## 6) Comparaison finale (PSNR, SSIM, LPIPS, diversité, temps, mémoire GPU)

> Statut : **terminé** (notebook `06_lpips_comparaison_finale`, Kaggle T4, ≈ 2 min de calcul). Fichiers : `results/resultats_lpips.csv`,
> `comparaison_finale.csv`, `comparaison_finale_moyennes.csv`, `lpips_taille_trou.png`, `compromis_final.png`.

### Ce qu'on a fait
- On a ajouté la dernière mesure demandée par le guide : **LPIPS**. Aucun nouvel entraînement : on recalcule Telea, on refait les
  4 propositions du GAN v2 avec les mêmes graines qu'avant, et on **réutilise** les propositions du PixelCNN déjà tirées dans le 04b.
- On a aussi mesuré la **« meilleure des 4 »** (ton idée : parmi les 4 propositions, celle qui ressemble le plus à l'original)
  et la **diversité LPIPS** (à quel point les 4 propositions sont différentes pour l'œil).
- Enfin, on a rassemblé toutes les mesures dans **un seul tableau final**.

### Notions clés
- **LPIPS** (*Learned Perceptual Image Patch Similarity*) : on donne les deux images à un réseau déjà entraîné à reconnaître des objets
  (AlexNet). On compare ce que le réseau « voit » : contours, textures, formes. **0 = identiques pour l'œil ; plus c'est bas, mieux c'est.**
  C'est la mesure la plus proche du jugement humain.
- **Pourquoi le PSNR et le LPIPS ne disent pas la même chose :** le PSNR compare les pixels un par un. Une image **floue** (une moyenne de
  couleurs) n'est jamais très loin de la bonne réponse, donc le PSNR la récompense. Une texture nette mais un peu décalée est très pénalisée.
  Le LPIPS fait l'inverse : il punit le flou et accepte une texture réaliste même si elle n'est pas au pixel près.

### Résultats (moyennes sur les 9 configurations)
| Méthode | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Diversité ↑ | Diversité LPIPS ↑ | LPIPS meilleure des 4 ↓ | Temps | Pic GPU |
|---|---|---|---|---|---|---|---|---|
| Telea | 11,90 | 0,784 | 0,249 | 0 | 0 | 0,249 | 11 ms | — (CPU) |
| GAN v2 | **12,73** | **0,818** | **0,124** | 7,2 | 0,005 | **0,121** | **2,4 ms** | 2,2 Go |
| PixelCNN T = 1,0 | 9,17 | 0,748 | 0,142 | **69,9** | 0,092 | 0,128 | 428 ms | 2,8 Go |
| PixelCNN T = 0,7 | 9,38 | 0,754 | 0,151 | 67,1 | **0,104** | 0,133 | 430 ms | 2,8 Go |

LPIPS selon la taille du trou : Telea 0,12 → 0,23 → **0,41** ; GAN v2 0,05 → 0,10 → 0,22 ; PixelCNN T = 1,0 0,07 → 0,13 → 0,23.

### Interprétation
1. **Le LPIPS réhabilite le PixelCNN.** En PSNR il était le dernier, loin derrière Telea (9,2 contre 11,9 dB). En LPIPS, il est **bien
   meilleur que Telea** (0,14 contre 0,25) et proche du GAN (0,12). Le flou de Telea « trichait » en PSNR.
2. **Le GAN v2 reste le plus fidèle** : meilleur LPIPS sur **7 configurations sur 9**. Mais sur les **grands trous carrés et centraux
   (40 %)**, le PixelCNN T = 1,0 le **rattrape** (0,232 contre 0,241 pour le carré ; égalité pour le central).
3. **La meilleure des 4 montre l'intérêt de la diversité.** Le GAN ne gagne presque rien (ses 4 propositions sont les mêmes).
   Le PixelCNN gagne nettement (LPIPS 0,142 → 0,128) et, **pour les trous de 40 %, sa meilleure proposition bat celle du GAN**
   (0,212 contre 0,217). Proposer plusieurs versions a donc une valeur mesurable.
4. **Température : la mesure change le verdict.** En PSNR, T = 0,7 est meilleur que 1,0 ; en LPIPS c'est l'inverse (0,151 contre 0,142).
   À basse température, les taches de couleur uniforme grossissent : plus proche « en moyenne », moins riche en texture.
   On garde T = 0,7 dans la démo pour ses couleurs plus proches du contexte, mais T = 1,0 est le meilleur réglage en LPIPS.
5. **Le graphique `compromis_final.png` résume tout le projet** : Telea en haut à gauche (ni fidèle ni varié), GAN en bas à gauche
   (fidèle, pas varié), PixelCNN en bas à droite (presque aussi fidèle pour l'œil, 20 fois plus varié).

### Questions probables du jury (comparaison finale)
1. **« Pourquoi le PixelCNN est-il le pire en PSNR mais presque le meilleur en LPIPS ? »**
   Parce que le PSNR compare les pixels un par un et favorise les images floues : une moyenne de couleurs est toujours « à peu près »
   juste. Le PixelCNN dessine des taches nettes qui ne tombent pas exactement au bon endroit : le PSNR les punit fort. Le LPIPS compare
   des textures et des contours, comme notre œil : il voit que le PixelCNN produit de la vraie matière, alors que Telea produit du flou.
2. **« Alors, quelle est la meilleure méthode ? »**
   Ça dépend de l'objectif. Pour **une** complétion fidèle et rapide : le GAN v2 (meilleur sur presque toutes les mesures, 2,4 ms).
   Pour **plusieurs** propositions, ce que demande le sujet : le PixelCNN, presque aussi fidèle pour l'œil, 20 fois plus varié, et
   dont la meilleure des 4 bat le GAN sur les grands trous. Telea reste une référence simple.
3. **« Comment avez-vous calculé LPIPS ? »**
   Avec le paquet `lpips` de l'article original (Zhang et al., 2018) et le réseau AlexNet, sur l'image entière en 128 × 128, entre
   l'original et la proposition 1 de chaque méthode, comme pour le PSNR et le SSIM. Les propositions du PixelCNN sont celles déjà tirées
   dans le notebook 04b : pas de nouveau tirage, donc des chiffres cohérents avec le reste.

## 7) Démo Gradio

> Statut : **fonctionne sur Kaggle avec les vrais modèles** (4 décembre 2026, GPU T4, `notebooks/05_demo_gradio.ipynb`,
> lien public `gradio.live`). Les 3 méthodes sont trouvées et les 143 images de test sont proposées en exemple.

### Ce qu'on a fait
- `demo/app.py` : l'application **« Atelier de restauration de zellige »**, faite avec **Gradio** (une bibliothèque Python
  qui crée une page web avec des boutons et des images, sans écrire de HTML).
- `notebooks/05_demo_gradio.ipynb` : clone le dépôt, installe Gradio, retrouve les modèles dans les entrées Kaggle, fait une
  vérification rapide (4 propositions par méthode sur une image de test), puis ouvre l'application avec un **lien public** temporaire.
- `demo/README.md` : comment la lancer sur Kaggle ou en local.

### Comment on s'en sert (3 étapes)
1. **Photo et zone abîmée** : on charge une photo (ou une image de test en exemple), puis on **peint en blanc** la zone abîmée.
   On peut aussi choisir un **trou automatique** (central, carré, fissures) de 5 à 45 % : c'est le même générateur que nos masques de test.
2. **Méthode** : Telea, GAN v2 ou VQ-VAE + PixelCNN, plus la **graine** et la **température** (PixelCNN seulement).
3. **Quatre propositions** : affichées côte à côte, avec le temps de calcul, la taille du trou et la diversité entre les 4.
   En bas, l'avertissement : *« Ces images sont des propositions plausibles, pas une reconstitution historique. »*

### Choix et pourquoi
- **Tout en 128 × 128** : les modèles n'ont vu que cette taille. Une photo quelconque est recadrée au carré central puis réduite.
  Le dessin au pinceau subit exactement le même recadrage, pour que la zone peinte tombe au bon endroit.
- **Le modèle reçoit l'image abîmée + le masque**, comme à l'entraînement. Les pixels connus ne sont jamais modifiés
  (vérifié : identiques à l'original pour les 3 méthodes).
- **Telea donne 4 fois la même image** : c'est une méthode sans hasard. On l'affiche quand même, pour montrer la différence avec
  les méthodes génératives (diversité 0).
- **Graine** : même graine = mêmes propositions (vérifié). Utile pour refaire exactement une démonstration devant le jury.
- **Robuste** : si un fichier de modèle manque, la méthode disparaît de la liste, mais l'application démarre quand même.
  Si on clique sans avoir peint de zone, un message explique quoi faire.
- **Pas de code dupliqué** : l'application réutilise `src/` (`completer` du GAN et du VQ-VAE, `creer_masque`, `diversite_trou`).
- PixelCNN : mode `rapide=True` et température **0,7** par défaut (meilleur compromis mesuré dans le 04b).

### Notions clés
- **Interface** : la partie visible d'un programme (boutons, images). Gradio la fabrique à partir de fonctions Python.
- **Lien public (share)** : Gradio crée une adresse `https://….gradio.live` qui permet d'ouvrir l'application tournant sur Kaggle
  depuis n'importe quel navigateur, pendant 72 h au maximum.
- **Masque dessiné** : la trace du pinceau est convertie en masque 0/1 (1 = pixel effacé), la même convention que partout dans le projet.

### Test réalisé
Sur CPU, avec de faux modèles (non entraînés) et de fausses images : chargement d'un exemple, dessin au pinceau dans le navigateur,
calcul des 4 propositions avec chaque méthode, message d'erreur si aucune zone n'est peinte. Tout fonctionne.

Puis sur Kaggle, avec les vrais modèles : image de test n° 5, trou carré 20 % placé automatiquement, GAN v2.
Les 4 propositions remplissent le trou avec des tesselles et des joints aux bonnes couleurs (bleu, brun, noir, crème),
mais elles sont presque identiques entre elles et un peu plus floues que le reste de l'image : exactement ce que disent les chiffres
(PSNR le meilleur des 3 méthodes, diversité ≈ 7/255).
Même image, même trou (même graine 0), **VQ-VAE + PixelCNN** (T = 0,7) : 4 propositions **très différentes** (diversité 82,9/255),
taches de couleurs du contexte (brun, noir, crème) mais aussi quelques éclats rouges/orange et bleus, aucune étoile, bord du carré visible ;
3,8 s pour les 4 (≈ 950 ms chacune sur GPU : une seule image à la fois, donc le GPU est peu rempli, contre ≈ 430 ms en lot dans le 04b).

**Attention, deux liens s'affichent** : le lien local (`127.0.0.1:7860`) désigne l'ordinateur de Kaggle et ne marche pas depuis
un autre ordinateur ; il faut ouvrir le **lien public** `https://….gradio.live` (valable tant que la cellule tourne, 72 h maximum).

### Questions probables du jury (démo)
1. **« Que se passe-t-il si on donne une grande photo prise avec un téléphone ? »**
   Elle est recadrée au carré central puis réduite en 128 × 128, la taille d'entraînement. Le résultat est donc en basse résolution :
   c'est une limite connue, liée à notre budget de calcul (12 Go de GPU, quelques heures d'entraînement).
2. **« Pourquoi les 4 propositions du GAN se ressemblent-elles autant ? »**
   Parce que le GAN a appris à beaucoup écouter la perte L1 (« être proche de l'original ») et peu le bruit d'entrée.
   C'est ce que mesure la diversité (7/255). Le PixelCNN, lui, donne 4 propositions vraiment différentes : la démo permet de le voir directement.
3. **« Comment empêcher qu'on prenne ces images pour une vraie restauration ? »**
   L'avertissement est affiché en permanence sous les résultats, on montre toujours l'image abîmée à côté, et on propose
   plusieurs versions : cela rappelle qu'il n'y a pas une seule « bonne » réponse.

## 8) Documents finaux : éthique, fiche du modèle, README, rapport

- **`docs/ethique.md`** : vérité historique (une proposition plausible n'est pas une restauration vraie), respect du savoir-faire des maâlems,
  droits des images et biais du dataset, usage détourné, coût environnemental (≈ 5-6 h de GPU T4), transparence (aide d'une IA déclarée).
- **`docs/model_card.md`** : fiche des deux modèles entraînés (architecture, données, entraînement, résultats, limites, usage prévu ou non).
- **`docs/licences.md`** : dataset, logiciels utilisés (PyTorch, OpenCV, lpips, Gradio…), aucune image extérieure.
- **`README.md`** : présentation du projet, tableau final, organisation du dépôt, ordre des notebooks, comment reproduire.
- **`report/rapport.md` → `report/rapport.pdf`** (7 pages) : introduction, données et protocole, méthodes, résultats (tableau final,
  taille du trou, exemples, température, compromis, meilleure des 4), démo, limites et éthique, conclusion, références.
  Pour regénérer le PDF : `python report/construire_pdf.py`.

### Questions probables du jury (éthique)
1. **« Votre outil pourrait-il servir à une vraie restauration ? »**
   Pas directement. Il propose des hypothèses visuelles, pas la vérité : la zone effacée est perdue. Une vraie restauration doit être
   décidée avec des artisans (maâlems) et des sources historiques. C'est pourquoi la démo affiche un avertissement permanent et montre 4 versions.
2. **« Aviez-vous le droit d'utiliser ces images ? »**
   Le dataset est sous licence ODbL / DbCL, qui autorise l'usage avec citation. Mais les images semblent venir du web (filigranes) : je ne
   les redistribue pas dans mon dépôt, je cite la source, et je ne publie que de petites figures d'exemple.
3. **« Quels biais a votre modèle ? »**
   Il a vu 697 photos surtout de style catalogue, propres et bien éclairées. Il connaît mal les styles régionaux rares et les vrais
   zelliges abîmés ; nos dégâts sont simulés par des formes géométriques. Il risque donc d'« uniformiser » les styles.

## 9) Soutenance (10 min) : diaporama et plan de démo

- **Diaporama** (14 diapositives, notes orales en français avec durées) : https://claude.ai/artifact/TY9m8fPbfJoFtxT6DHuVfn
  Plan : couverture → objectif → données → 3 méthodes → mesures → Telea vs GAN → PixelCNN → tableau final →
  PSNR contre LPIPS → compromis (meilleure des 4) → taille du trou → démo → limites et éthique → conclusion.
  À compléter : **[Prénom Nom] · [date]** sur la couverture.
- **Message principal** : aucune méthode n'est à la fois fidèle et variée. Le GAN v2 donne *une* bonne complétion ;
  le VQ-VAE + PixelCNN donne *plusieurs* hypothèses, presque aussi fidèles pour l'œil (LPIPS), et sa meilleure des 4 bat le GAN à 40 %.

### Checklist du jour J
1. La veille : relire les notes de chaque diapositive et chronométrer (≈ 10 min, démo comprise).
2. ≈ 30 min avant : sur Kaggle, **arrêter toute autre session**, ouvrir le notebook de la démo (05), vérifier GPU + Internet + les 3 entrées,
   exécuter les cellules une par une et ouvrir le lien **gradio.live** (pas le 127.0.0.1).
3. Préparer un exemple (ex. image 5, trou carré 20 %) : GAN puis VQ-VAE + PixelCNN sur le même trou.
4. Plan B si le lien ne marche pas : les captures de la diapositive « Démo » suffisent.
5. Après la soutenance : arrêter la session Kaggle (sinon elle consomme le quota GPU).

### Questions probables du jury (soutenance)
1. **« Si vous deviez choisir une seule méthode ? »**
   Ça dépend du besoin : pour une seule image fidèle et rapide, le GAN v2 ; pour proposer plusieurs hypothèses à un expert
   (l'objectif du sujet), le VQ-VAE + PixelCNN.
2. **« Pourquoi le PSNR et le LPIPS ne disent pas la même chose ? »**
   Le PSNR compare pixel par pixel : une image floue « moyenne » est récompensée. Le LPIPS compare comme un œil (réseau de neurones) :
   il punit le flou. Telea a un meilleur PSNR que le PixelCNN mais un bien moins bon LPIPS.
3. **« Qu'est-ce que vous feriez avec plus de temps ? »**
   Régulariser le PixelCNN (il sur-apprend), forcer la diversité du GAN, exploiter la répétition du motif du zellige
   (copier une partie intacte du motif), et passer à une résolution plus grande.

### Choisir ses images pour la démo
Les 143 images de test sont sur le PC dans `data/processed/exemples_test/` (`000.png` à `142.png`), avec une planche numérotée
`planche_143_images_test.png`. Ce dossier n'est **pas** dans Git (images du dataset non redistribuées). Le numéro sur la planche
est le même que celui du curseur « Exemple » de la démo ; on peut aussi charger directement le fichier PNG.

## 10) Rapport final en LaTeX

- Le rapport officiel est maintenant **`report/rapport.tex` → `report/rapport.pdf`**, mis en page avec **LaTeX** (le logiciel utilisé
  pour les articles scientifiques) : page de titre avec les noms **KORCHI Aya, BELBIAD Meryem Marjana, AZOUGAGH Younes**, résumé,
  table des matières, sections numérotées, tableaux et figures numérotés, références numérotées [1]…[8].
- Longueur : page de titre + **7 pages** (le guide demande 6 à 8).
- Contenu identique à `report/rapport.md` (version Markdown gardée comme brouillon).
- **Pour le refaire** après une modification : soit sur Overleaf (envoyer `rapport.tex` + les images de `results/`),
  soit avec Tectonic : `tectonic -X compile report/rapport.tex`.

### Questions probables du jury
1. **« Pourquoi LaTeX ? »** C'est l'outil standard des rapports scientifiques : numérotation automatique des sections, figures,
   tableaux et références, et formules mathématiques propres (par exemple la perte du GAN).
2. **« Que veulent dire les flèches ↑ et ↓ dans les tableaux ? »** ↑ : plus la valeur est haute, mieux c'est (PSNR, SSIM, diversité) ;
   ↓ : plus elle est basse, mieux c'est (LPIPS).
3. **« Pourquoi certaines cases ont un tiret ? »** La mesure n'a pas été calculée (LPIPS pour T = 0,5) ou n'a pas de sens
   (mémoire GPU de Telea, qui tourne sur processeur).

## 11) Finitions
- Les 3 auteurs (**KORCHI Aya, BELBIAD Meryem Marjana, AZOUGAGH Younes**) apparaissent dans le README, le rapport LaTeX,
  ce carnet et sur la couverture du diaporama.
- `docs/presentation_projet_et_application.pdf` est ajouté au dépôt (document de présentation du projet et de l'application).
- Reste à faire par l'équipe : se répartir les diapositives, répéter (≈ 10 min), relancer la démo sur Kaggle le jour J.

## 12) Application permanente sur Hugging Face Spaces

**Ce qu'on a fait.** La démo Kaggle ne marche que pendant que le notebook tourne. Pour avoir un **lien permanent**, on a préparé
une version pour **Hugging Face Spaces**, un site gratuit qui héberge des applications Gradio. Le programme
`demo/preparer_space.py` rassemble dans `build/space/` tout ce qu'il faut : l'application, le code `src/`, les 3 modèles
entraînés et une page de présentation. Aucune image du dataset n'est copiée (pas de redistribution).

**Notion clé : GPU contre processeur (CPU).** L'offre gratuite n'a pas de GPU. Un GPU fait des milliers de calculs en même temps ;
un processeur en fait beaucoup moins. Résultats mesurés sur le PC (4 cœurs), pour 4 propositions :

| Méthode | Sans GPU | Avec GPU (Kaggle) |
|---|---|---|
| Telea | 3-30 ms | 11 ms (déjà sur CPU) |
| GAN v2 | 0,3-0,8 s | ≈ 10 ms |
| VQ-VAE + PixelCNN | **65 s (trou 20 %) à 130 s (40 %)** | ≈ 4 s |

Le PixelCNN est lent car il tire les tesselles **une par une** (jusqu'à plusieurs centaines de passages du réseau), alors que le
GAN complète l'image en **un seul passage**. Sans GPU, l'application propose donc le GAN par défaut et prévient que le PixelCNN est lent.

**Pour publier** : créer un compte sur huggingface.co, *New Space* → SDK Gradio → CPU basic (gratuit), puis glisser tout le contenu
de `build/space/` dans *Files → Add file → Upload files*. Détails dans `demo/README.md`.

### Questions probables du jury
1. **« Peut-on tester votre application sans vous ? »** Oui, avec le lien Hugging Face, toujours en ligne. Elle est plus lente
   que sur Kaggle car elle n'a pas de GPU ; pour la soutenance, on utilise la version Kaggle.
2. **« Pourquoi le PixelCNN est-il si lent sans GPU, et pas le GAN ? »** Le GAN produit toute l'image en un seul calcul. Le PixelCNN
   décide case par case : pour un trou de 20 %, environ 290 cases, donc environ 290 passages du réseau.
3. **« Avez-vous mis les images du dataset en ligne ? »** Non : seulement le code et les modèles entraînés. L'utilisateur charge
   sa propre photo de zellige.

**Mise à jour (13/12/2026).** Le compte Hugging Face est créé, mais Hugging Face demande désormais un abonnement payant (PRO)
pour héberger une application Gradio ; seuls les sites statiques restent gratuits. On garde donc **la démo Kaggle** (gratuite,
avec GPU) pour la soutenance. Le dossier `build/space/` reste prêt si un lien permanent devient nécessaire.
Réponse possible au jury : « Le lien permanent existe techniquement (application testée sans GPU), mais l'hébergement Gradio
est devenu payant ; la démo en direct se fait sur Kaggle. »

## 13) Guide pour comprendre et expliquer le projet
`docs/guide_projet.pdf` (source `docs/guide_projet.tex`, compilé avec Tectonic) : tout le projet en français simple, étape par
étape (données, trous, mesures, Telea, GAN, VQ-VAE + PixelCNN, résultats, démo, limites et éthique), avec des images pour
comprendre, les chiffres à connaître, un plan de présentation à trois, 13 questions du jury avec réponses et un petit dictionnaire.

## 14) Diaporama PowerPoint (`report/soutenance.pptx`)

**Ce qu'on a fait.** On a refait le diaporama en fichier PowerPoint (.pptx). On peut l'ouvrir, le modifier et le projeter sans Internet. Il reprend les 14 diapositives du diaporama en ligne, avec les mêmes chiffres (tirés de `results/comparaison_finale*.csv`).
- Couleurs zellige : vert, ocre et bleu. Une petite étoile à 8 branches apparaît sur chaque page.
- Les graphiques des diapositives 9, 10 et 11 sont de **vrais graphiques PowerPoint**, pas des images : on peut changer un chiffre ou une couleur directement.
- Les **notes de l'orateur** (ce qu'il faut dire, avec un temps indicatif) sont sous chaque diapositive : menu *Affichage → Page de commentaires*, ou en bas de l'écran en mode *Présentateur*.

**Comment l'utiliser.**
- Ouvrir `report/soutenance.pptx` dans PowerPoint, puis lancer avec F5. *Alt + F5* lance le mode Présentateur, qui affiche les notes.
- À trois, se partager les diapositives : par exemple 1-5, puis 6-11, puis 12-14 avec la démo.
- Les notes disent « nous » pour la couverture et le reste, à adapter si besoin.

**Questions probables du jury**
1. *Pourquoi un graphique fidélité / diversité ?* Parce que le sujet demande plusieurs propositions : une méthode fidèle mais sans diversité (le GAN) ne répond qu'à moitié. Le graphique montre les deux d'un coup.
2. *Pourquoi le classement change entre PSNR et LPIPS ?* Le PSNR récompense une couleur moyenne floue ; le LPIPS juge comme un œil et punit ce flou.
3. *Quelle méthode choisiriez-vous ?* Le GAN v2 pour une seule réparation fidèle et rapide. Le PixelCNN pour proposer plusieurs hypothèses à un artisan, ce qui est l'objectif du sujet.

## 15) Explication du diaporama et script oral (`docs/explication_diaporama.pdf`)

**Ce qu'on a fait.** Un PDF de 15 pages qui suit `report/soutenance.pptx`. La première page donne le déroulé en 10 min (3 parties), les 5 chiffres à connaître et des conseils pour le jour J. Ensuite, **une page par diapositive** :
- l'image de la diapositive ;
- ce qu'elle montre ;
- l'explication en détail ;
- une question probable du jury avec sa réponse ;
- **en bas, le script à dire au prof**, avec le temps visé (10 min 30 au total).

Source : `docs/explication_diaporama.tex`, avec les images dans `docs/diapos/` (s01.jpg à s14.jpg). Pour le recompiler : `tectonic -X compile docs/explication_diaporama.tex`.

**Questions probables du jury**
1. *Vous lisez un texte ?* Non : le script sert à répéter. Le jour J, on dit les idées avec nos mots, en regardant le jury.
2. *Qui présente quoi ?* Une personne par partie : diapositives 1-5, 6-11, puis 12-14 avec la démo.
3. *Combien de temps pour la démo ?* Environ 1 min : le même trou avec le GAN puis avec le PixelCNN, pour montrer le compromis.

## 16) Lancer le projet sur un autre PC (`docs/installation_pc.pdf`)

**Ce qu'on a fait.** Un guide de 2 pages pour qu'une autre personne lance la démo sur son PC Windows, sans carte graphique, en 7 étapes :
1. récupérer le projet : le zip complet, ou GitHub + les 3 modèles envoyés à part ;
2. installer Python 3.12 ;
3. ouvrir PowerShell dans le dossier ;
4. créer l'environnement `.venv` ;
5. installer les bibliothèques ;
6. lancer `demo/app.py --modeles modeles` ;
7. ouvrir http://127.0.0.1:7860.

Le guide se termine par un tableau des problèmes fréquents.

On a aussi corrigé `requirements.txt` : il manquait `pyyaml`, que lit `src/train_gan.py`, et sans lequel le GAN ne se charge pas.

**Questions probables du jury**
1. *Peut-on tester votre démo sans Kaggle ?* Oui, sur n'importe quel PC Windows. Telea et le GAN répondent en moins d'une seconde ; le PixelCNN prend 1 à 2 minutes sans GPU.
2. *Pourquoi les modèles ne sont-ils pas sur GitHub ?* Ce sont de gros fichiers (76 Mo en tout) : on ne met pas de fichiers lourds dans Git, on les transmet à part.
3. *Pourquoi un environnement `.venv` ?* Pour installer les bibliothèques du projet dans une boîte séparée, sans risquer de casser d'autres programmes du PC.

## 17) Diaporama complété : un plan et le schéma du code (16 diapositives)

**Ce qu'on a fait.** On a ajouté deux diapositives à `report/soutenance.pptx` :
- **Diapositive 2, le plan** : les 4 parties de la présentation (problème et données ; méthodes et code ; résultats ; démo, limites et conclusion), avec les numéros des diapositives de chacune.
- **Diapositive 6, l'organisation du code** : le schéma du projet en 3 zones. Les **données** (`download.py`, notebook 01, `data.py`, `masks.py`) alimentent les **méthodes** (`gan.py` + `train_gan.py` ; `vqvae.py`, `pixelcnn.py` + `train_vqvae.py` ; Telea), elles-mêmes notées et utilisées par l'**évaluation et la démo** (`metrics.py`, `results/`, `demo/app.py`). Le schéma est redessiné directement dans PowerPoint, en français, donc on peut le modifier.

Les autres diapositives sont décalées : l'ancienne diapositive 2 devient la 3, etc. `docs/explication_diaporama.pdf` a été mis à jour : 17 pages, avec une page et un script oral pour chaque nouvelle diapositive. Le script complet dure environ 11 min 25 ; pour tenir 10 minutes, raccourcir les diapositives 4, 6 et 7.

**Questions probables du jury**
1. *Comment votre code est-il organisé ?* En trois blocs : les données, les méthodes (un fichier pour décrire chaque modèle, un pour l'entraîner) et l'évaluation avec la démo. Le code réutilisable est dans `src/`, et les notebooks l'importent.
2. *Comment être sûr que la comparaison est juste ?* Toutes les méthodes utilisent le même `data.py` et le même `masks.py` : les mêmes images et les mêmes trous de test.
3. *Pourquoi Telea est-il à part sur le schéma ?* Parce qu'il n'apprend rien : il n'a ni modèle ni entraînement, c'est la référence.

## 18) Rapport : section « Outils utilisés »

**Ce qu'on a fait.** À la fin du rapport (`report/rapport.tex`, `.pdf` et `.md`), la note isolée sur l'aide de l'IA est remplacée par un court paragraphe **« Outils utilisés »**. Il cite le dépôt GitHub, Kaggle (GPU T4), PyTorch, OpenCV, scikit-image, LPIPS, Gradio et LaTeX. La déclaration de l'aide de l'IA y est reformulée : « Un assistant d'IA a servi d'aide à la programmation et à la rédaction ; les choix expérimentaux, les entraînements et l'analyse des résultats sont les nôtres. » Le rapport fait toujours 8 pages : page de titre + 7 pages (bibliographie un peu plus petite, deux figures légèrement réduites).

**Pourquoi.** La déclaration reste honnête et conforme aux règles habituelles, mais elle devient une information parmi les autres outils, au lieu d'une note à part.

**Questions probables du jury**
1. *Avez-vous utilisé une IA ?* Oui, comme aide pour le code et la rédaction, et c'est déclaré. Nous avons choisi les expériences, lancé les entraînements, vérifié et interprété les résultats.
2. *Quels outils avez-vous utilisés ?* Kaggle pour le GPU, PyTorch pour les modèles, OpenCV pour Telea, scikit-image et LPIPS pour les mesures, Gradio pour la démo, GitHub pour le code.
3. *Pouvez-vous expliquer une partie du code vous-mêmes ?* Oui : par exemple `masks.py`, qui fabrique les trous, ou la boucle d'entraînement du GAN (perte L1 dans le trou × 100 + perte de l'expert).

## 19) Diaporama : nouveau style, même contenu

**Ce qu'on a fait.** `report/soutenance.pptx` a un nouveau style : fond vert très sombre et or, titres en Palatino, étoiles à 8 branches, exemples présentés comme des tableaux de musée, transition en fondu. La couverture montre une mosaïque de zellige **dont il manque des tesselles**, dessinée par code (ce n'est pas une photo). Sur la diapositive 4, trois petits dessins montrent les formes de trous.

**Ce qui n'a pas changé.** Les textes, les notes de l'orateur, les chiffres des graphiques et les images de résultats sont identiques à la version précédente (comparaison automatique des deux fichiers). Les graphiques et le tableau restent modifiables dans PowerPoint. `docs/explication_diaporama.pdf` montre les nouvelles images.

**Questions probables du jury**
1. *D'où vient la mosaïque de la couverture ?* Elle est dessinée par un programme : un réseau d'étoiles à 8 branches et de croix, un motif classique du zellige. Ce n'est pas un résultat de nos modèles.
2. *Pourquoi manque-t-il des tesselles ?* Pour montrer le sujet : une partie du motif est perdue, et on cherche à la compléter.
3. *Que veulent dire les couleurs ?* Dans les graphiques, chaque méthode garde la même : bleu pour Telea, vert pour le GAN, ocre pour le PixelCNN.

## 20) Rapport : fond blanc, logos EMSI et Honoris, résumé et table des matières chacun sur sa page

**Ce qu'on a fait.** `report/rapport.pdf` a un fond blanc partout, avec le logo **EMSI** à gauche et le logo **Honoris** à droite dans l'en-tête de chaque page. Le **résumé** est seul sur sa page, la **table des matières** aussi. Le titre du projet et les noms sont passés en pied de page. Les figures sont plus grandes ; le texte n'a pas changé.

**Nombre de pages.** 10 pages en tout : couverture, résumé, table des matières, puis **7 pages de contenu numérotées de 1 à 7** (le guide demande 6 à 8 pages).

**Lien GitHub.** Le lien du projet, https://github.com/ayakorchi1/inpainting-patrimoine, est écrit sur la couverture du rapport, dans « Outils utilisés », en haut du `README.md` et dans le `LISEZMOI.txt` du zip. Le dépôt est public : le prof l'ouvre sans compte. Les 3 modèles entraînés sont trop lourds pour Git : ils sont publiés à côté du code, dans une **Release** (https://github.com/ayakorchi1/inpainting-patrimoine/releases/latest).

**Script oral.** `docs/script_pages_1_a_6.pdf` (3 pages) : le texte à dire pour les diapositives 1 à 6, avec l'image et la durée de chacune ; environ 3 min 40.

**Questions probables du jury**
1. *Votre rapport fait 10 pages, pas 8 ?* Le contenu fait 7 pages ; la couverture, le résumé et la table des matières sont à part.
2. *Avec quoi est-il écrit ?* En LaTeX : `report/rapport.tex`. Sur Overleaf, choisir XeLaTeX et garder les dossiers `results/` et `report/images/`.
3. *Où est l'essentiel si on lit vite ?* Dans le résumé (page 2 du PDF) et le tableau 1 : le GAN est le plus fidèle, le PixelCNN le plus varié.
