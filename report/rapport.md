---
title: "Restaurer le patrimoine par inpainting : le zellige marocain"
subtitle: "Comparaison d'OpenCV Telea, d'un GAN et d'un VQ-VAE + PixelCNN pour compléter des zelliges abîmés"
---

# 1. Introduction

Le **zellige** est une mosaïque de carreaux de terre cuite émaillée, taillés à la main et assemblés selon des règles géométriques
précises (étoiles à 8, 12 ou 16 branches, symétries). Avec le temps, des carreaux tombent ou se brisent. Avant toute restauration,
il serait utile de **visualiser plusieurs hypothèses** pour la zone manquante.

C'est un problème d'**inpainting** : à partir d'une image dont une zone est effacée (le *trou*), produire une image complète.
La zone effacée est perdue ; il n'existe pas une seule « bonne » réponse. L'objectif du projet est donc de **proposer plusieurs
complétions cohérentes**, et non une seule.

Nous comparons trois familles de méthodes, de la plus simple à la plus générative :

1. **OpenCV Telea** : un algorithme classique, sans apprentissage ;
2. un **GAN** (réseau génératif adverse) qui apprend à compléter en une seule passe ;
3. un **VQ-VAE + PixelCNN** qui transforme l'image en « tesselles » de code et tire au sort les tesselles manquantes une à une.

Nous mesurons la fidélité (**PSNR, SSIM, LPIPS**), la **diversité** des propositions, le **temps** et la **mémoire GPU**,
en étudiant l'effet de la **taille du trou**. Contrainte : tout doit tourner sur Kaggle avec au plus 12 Go de mémoire GPU.
Une **démo Gradio** permet de charger une image, de marquer la zone abîmée et d'obtenir 4 propositions.

# 2. Données et protocole

**Données.** Dataset Kaggle *Moroccan Zellige* (licence ODbL / DbCL) : 1 560 images 256 × 256. Nous gardons uniquement les
**983 vrais zelliges** (classe `true`), avec le découpage d'origine : **697 entraînement / 143 validation / 143 test**.
Les images sont réduites en **128 × 128** (bicubique) pour tenir dans le budget de calcul.

**Trous.** Pour l'évaluation, les trous sont **fixés une fois pour toutes** (graine 2026) afin que toutes les méthodes soient
jugées sur exactement les mêmes images : 3 formes — **central** (carré au centre), **carré** (position aléatoire),
**irrégulier** (traits épais façon fissures) — × 3 tailles — **10, 20, 40 %** de l'image — soit **9 configurations**
× 143 images. À l'entraînement, chaque image reçoit un nouveau trou tiré au hasard (forme au hasard, 5 à 45 %).
Convention : masque binaire, 1 = pixel effacé. Les pixels connus ne sont jamais modifiés : la sortie d'un modèle n'est gardée
que dans le trou.

**Mesures.**

- **PSNR** (dB, plus haut = mieux) : écart pixel à pixel avec l'original, calculé **uniquement dans le trou**.
- **SSIM** (0 à 1, plus haut = mieux) : ressemblance de structure (contrastes, contours), sur l'image entière.
- **LPIPS** (plus bas = mieux) : distance « perceptive » mesurée par un réseau pré-entraîné (AlexNet), plus proche du jugement humain.
- **Diversité** : écart moyen (échelle 0-255) entre les 4 propositions d'une même image, dans le trou ; aussi mesurée en LPIPS.
- **Meilleure des 4** : pour chaque image, la proposition la plus proche de l'original.
- **Temps** par proposition et **pic de mémoire GPU**.

PSNR, SSIM et LPIPS sont calculés sur la **proposition 1** de chaque méthode, pour que la comparaison soit équitable.
Toutes les expériences ont tourné sur un GPU **NVIDIA T4** (Kaggle).

# 3. Méthodes

## 3.1 Référence : OpenCV Telea

L'algorithme de **Telea** (2004) remplit le trou du bord vers le centre : chaque pixel reçoit une moyenne pondérée de ses voisins
déjà connus, en suivant la direction des contours. Il n'apprend rien et n'a aucun hasard : **une seule réponse**, toujours la même.
Il sert de référence : une méthode apprise doit faire mieux pour justifier son coût. (Navier-Stokes, testé aussi, donne des
résultats quasi identiques : 11,89 dB contre 11,90 dB.)

## 3.2 GAN d'inpainting

**Générateur** : un **U-Net** (encodeur-décodeur avec connexions directes entre niveaux de même taille) qui reçoit 5 canaux :
l'image trouée (3), le masque (1) et un **bruit** aléatoire (1), censé produire des propositions différentes.
**Discriminateur** : un **PatchGAN** qui juge, case par case (14 × 14), si chaque morceau d'image est vrai ou généré ;
une normalisation spectrale stabilise l'entraînement. **Perte** du générateur : **100 × L1 dans le trou** (rester proche de
l'original) + perte adverse *hinge* (tromper le discriminateur).

- **v1** : 150 epochs, 18 min, pic 2,03 Go. Mieux que Telea sur 9/9 configurations (+0,47 dB), mais motif quadrillé, flou.
- **v2** : ajout de **4 blocs résiduels dilatés** (dilatations 1, 2, 4, 8) au niveau 16 × 16. Une convolution dilatée
  « regarde plus loin » sans ajouter de paramètres : le réseau voit davantage de contexte autour du trou. 300 epochs,
  sélection du meilleur modèle sur le SSIM de validation, 40 min, pic 2,21 Go, 10,07 M paramètres. **Version finale.**

## 3.3 VQ-VAE + PixelCNN

Cette méthode procède en deux temps, sur le principe d'un **jeu de tesselles** :

1. **VQ-VAE** (0,83 M paramètres) : un encodeur réduit l'image 128 × 128 en une grille **32 × 32** ; chaque case est remplacée
   par le plus proche des **512 codes** d'un dictionnaire appris (chaque code ≈ un petit motif de 4 × 4 pixels). Un décodeur
   reconstruit l'image à partir de la grille de codes. Reconstruction en validation : **PSNR 20,8 dB, SSIM 0,842**, les 512 codes
   utilisés. 7,6 min, 0,37 Go.
2. **PixelCNN conditionnel** (7,0 M paramètres, 12 couches *gated*, sans angle mort) : il apprend la probabilité de chaque code
   sachant les codes déjà placés (au-dessus et à gauche) et le **contexte** des codes connus autour du trou (branche non causale
   à convolutions dilatées). Pour compléter, on **tire au sort** les codes du trou un par un, dans l'ordre de lecture,
   puis on décode. Chaque tirage donne une proposition différente : c'est ce qui crée la diversité.
   Le trou est d'abord pré-rempli par Telea pour que les codes au bord du trou soient moins abîmés, et une marge d'une case
   autour du trou est redessinée.

Le PixelCNN a été entraîné 100 epochs (58 min, pic 2,63 Go) sur les codes des 697 images × 8 symétries, avec une banque de
20 000 trous aléatoires. Il **sur-apprend** : la perte de validation est minimale à l'epoch 25 (4,66, soit l'équivalent d'une
hésitation entre ≈ 100 codes par case) puis remonte (5,50) pendant que la perte d'entraînement continue de baisser (3,03).
Le modèle de l'epoch 25 est conservé.

**Température.** Au moment du tirage, on peut diviser les scores du réseau par une température T : T < 1 rend le tirage plus
« prudent ». Nous avons testé **T = 1,0 ; 0,7 ; 0,5** sans réentraîner (1 h 52 au total). Une accélération du tirage
(ne calculer, à chaque case, que les images dont le trou contient cette case) donne les mêmes résultats moyens en 2 fois moins
de temps.

# 4. Résultats

## 4.1 Tableau général

Moyennes sur les 9 configurations (143 images de test × 9 trous, 4 propositions par image) :

| Méthode | PSNR trou (dB) ↑ | SSIM ↑ | LPIPS ↓ | Diversité (/255) ↑ | Diversité LPIPS ↑ | Temps / proposition | Pic GPU |
|---|---|---|---|---|---|---|---|
| Telea (OpenCV) | 11,90 | 0,784 | 0,249 | 0 | 0 | 11 ms (CPU) | — |
| GAN v2 | **12,73** | **0,818** | **0,124** | 7,2 | 0,005 | **2,4 ms** | 2,2 Go |
| VQ-VAE + PixelCNN, T = 1,0 | 9,17 | 0,748 | 0,142 | **69,9** | 0,092 | 428 ms | 2,8 Go |
| VQ-VAE + PixelCNN, T = 0,7 | 9,38 | 0,754 | 0,151 | 67,1 | **0,104** | 430 ms | 2,8 Go |

**Fidélité.** Le **GAN v2** est le meilleur sur toutes les mesures de fidélité : +0,83 dB de PSNR et +0,034 de SSIM par rapport à
Telea, meilleur sur les **9 configurations**. Le **PixelCNN** est nettement en dessous de Telea (≈ 9,4 dB contre 11,9 dB).
**Mais le LPIPS raconte une autre histoire** : pour l'œil, le PixelCNN (0,142) est **bien plus proche de l'original que Telea** (0,249)
et proche du GAN (0,124). Le PSNR récompense le flou : une moyenne de couleurs est « en moyenne » proche de n'importe quelle réponse,
alors qu'une texture nette mais décalée est lourdement pénalisée. Le LPIPS, qui compare des contours et des textures, pénalise
au contraire le flou de Telea. Les deux mesures sont donc complémentaires, et juger le PixelCNN au seul PSNR serait injuste.

**Diversité.** Telea n'a aucune diversité (une seule réponse). Les 4 propositions du GAN sont **presque identiques** (7,2 / 255) :
le générateur a appris à ignorer son bruit d'entrée, car la perte L1 (× 100) récompense une réponse moyenne unique. Le PixelCNN
produit des propositions **dix fois plus variées** (67 / 255 à T = 0,7).

**Coût.** Le GAN complète une image en **2,4 ms**, Telea en 11 ms (sur CPU), le PixelCNN en **≈ 430 ms** par proposition,
car il décide case par case (jusqu'à 1 024 passages du réseau). Toutes les méthodes restent très loin de la limite de 12 Go
(pic : 3,1 Go pour le PixelCNN).

## 4.2 Effet de la taille du trou

| Méthode | PSNR 10 % | 20 % | 40 % | SSIM 10 % | 20 % | 40 % | Diversité 10 % | 40 % |
|---|---|---|---|---|---|---|---|---|
| Telea | 12,11 | 11,85 | 11,73 | 0,910 | 0,817 | 0,624 | 0 | 0 |
| GAN v2 | **12,87** | **12,72** | **12,59** | **0,926** | **0,848** | **0,680** | 8,9 | 5,6 |
| PixelCNN T = 0,7 | 9,56 | 9,37 | 9,19 | 0,894 | 0,789 | 0,579 | 65,2 | 68,6 |

| LPIPS ↓ | 10 % | 20 % | 40 % |
|---|---|---|---|
| Telea | 0,119 | 0,225 | 0,405 |
| GAN v2 | **0,049** | **0,102** | **0,219** |
| PixelCNN T = 1,0 | 0,069 | 0,125 | 0,230 |
| PixelCNN T = 0,7 | 0,071 | 0,134 | 0,248 |

- Toutes les méthodes se dégradent quand le trou grandit ; le **SSIM** chute fortement (0,91 → 0,62 pour Telea) car il est mesuré
  sur l'image entière et la part inventée augmente.
- L'avance du GAN v2 sur Telea **grandit avec le trou** en SSIM (+0,016 à 10 % ; +0,056 à 40 %) : c'est là que les blocs dilatés,
  qui voient plus loin, sont utiles.
- La diversité évolue en sens inverse selon la méthode : elle **baisse** pour le GAN (8,9 → 5,6) et **monte** pour le PixelCNN
  (65 → 69) : plus il y a de cases à tirer, plus les propositions s'écartent.
- La **forme** compte aussi : les trous irréguliers (fissures) sont les plus faciles pour toutes les méthodes (pixels connus toujours
  proches), sauf pour le PixelCNN qui ne profite pas de cet avantage, car un trou fin touche beaucoup de cases de sa grille 32 × 32.

- En LPIPS, Telea s'effondre avec la taille du trou (0,12 → 0,41) : son flou devient très visible. Le **GAN v2 est le meilleur sur
  7 configurations sur 9** ; sur les grands trous carrés et centraux (40 %), le **PixelCNN T = 1,0 le rattrape** (0,232 contre 0,241
  pour le carré, égalité pour le central).

![LPIPS en fonction de la taille du trou, pour chaque forme (plus bas = mieux).](../results/lpips_taille_trou.png)

## 4.3 Exemples visuels

![Trou central 10 / 20 / 40 % : image abîmée, Telea, GAN v2, originale.](../results/gan_exemples_v2.png)

![GAN v2, trou central 40 % : les 4 propositions (graines différentes) sont presque identiques.](../results/gan_propositions_v2.png)

![VQ-VAE + PixelCNN, trou central 40 % : 4 propositions pour chaque température (1,0 / 0,7 / 0,5), à comparer à l'original (à droite).](../results/vqvae_temperature_propositions.png)

- **Telea** : un flou de couleurs moyennes qui s'étire depuis les bords ; aucun contour net.
- **GAN v2** : de vraies **tesselles arrondies séparées par des joints clairs**, aux bonnes couleurs, mais un motif **générique** :
  l'étoile ne se prolonge pas dans le trou, et le raccord reste visible pour les grands trous. Les 4 propositions se ressemblent.
- **PixelCNN** : 4 propositions **réellement différentes**, mais un aspect de **granito** : des taches de couleurs juxtaposées,
  sans aucune ligne droite ni étoile, avec parfois des couleurs absentes de l'image (rouge, orange). En baissant la température,
  les taches grossissent et les couleurs se rapprochent du contexte ; à T = 0,5, une proposition devient presque uniforme
  (le modèle répète le code le plus fréquent, le joint crème).

## 4.4 Température du PixelCNN

| Température | PSNR | SSIM | Diversité |
|---|---|---|---|
| 1,0 | 9,17 | 0,748 | 69,9 |
| **0,7** | **9,38** | 0,754 | 67,1 |
| 0,5 | 9,37 | **0,757** | 62,2 |

En LPIPS, l'ordre s'inverse : T = 1,0 (0,142) est **meilleur** que T = 0,7 (0,151). Baisser la température agrandit les taches
de couleur uniforme : plus proche « en moyenne » (PSNR), mais moins riche en texture (LPIPS).

Baisser la température donne le compromis attendu — un peu plus de fidélité, un peu moins de diversité — mais l'effet est
**petit** (+0,2 dB) et dépend de la mesure. **T = 0,7** est gardé pour la démo, pour ses couleurs plus proches du contexte à l'œil ; T = 1,0 reste le meilleur réglage en LPIPS. La limite du
PixelCNN ne vient donc pas du tirage mais de **ce qu'il a appris** (sur-apprentissage, 697 images, aucune vue d'ensemble de la
géométrie).

## 4.5 Le compromis fidélité / diversité

![Compromis fidélité / diversité, en LPIPS (moyenne des 9 configurations) : en bas = plus fidèle, à droite = plus varié.](../results/compromis_final.png)

Le graphique résume le projet : **Telea** (en haut à gauche) n'est ni fidèle ni varié ; le **GAN v2** (en bas à gauche) est fidèle
mais sans diversité ; le **PixelCNN** (en bas à droite) est presque aussi fidèle pour l'œil et **vingt fois plus varié**.
Aucune méthode n'atteint le coin idéal (en bas à droite et plus bas encore).

**Meilleure des 4.** Si l'on garde, pour chaque image, la proposition la plus proche de l'original, le GAN ne gagne presque rien
(LPIPS 0,124 → 0,121 ; PSNR +0,02 dB) puisque ses 4 propositions sont identiques. Le PixelCNN T = 1,0 gagne nettement
(LPIPS 0,142 → 0,128 ; PSNR 9,17 → 9,63 dB) et, **pour les trous de 40 %, sa meilleure proposition est plus proche de l'original
que celle du GAN** (LPIPS 0,212 contre 0,217). Autrement dit, proposer plusieurs versions a une valeur mesurable : parmi 4 tirages
variés, l'un tombe souvent plus près de la vérité que la réponse unique du GAN.

# 5. Démo

L'application Gradio « **Atelier de restauration de zellige** » (`demo/app.py`) permet de : (1) charger une photo ou une image de
test ; (2) peindre la zone abîmée au pinceau, ou choisir un trou automatique (central, carré, fissures, 5-45 %) ;
(3) choisir la méthode, la graine et la température ; (4) obtenir **4 propositions** côte à côte, avec le temps de calcul et la
diversité. Toute image est recadrée au carré central puis réduite en 128 × 128. Un avertissement reste affiché :
*« Ces images sont des propositions plausibles, pas une reconstitution historique. »* Lancée sur Kaggle (GPU T4) avec un lien public,
elle répond en quelques millisecondes pour le GAN et en ≈ 4 s pour les 4 propositions du PixelCNN.

# 6. Limites et éthique

- **Aucune méthode ne retrouve la géométrie** du zellige. Les modèles apprennent des textures locales (tesselles, joints, couleurs),
  pas la règle globale du motif, qui s'étend bien au-delà du trou. Les mesures pixel à pixel (PSNR) pénalisent d'ailleurs toute
  proposition plausible mais différente de l'original : elles ne disent pas tout de la qualité d'une méthode diverse.
- **Données** : 697 images d'entraînement, en 128 × 128, surtout des photos de « catalogue » ; des filigranes sur certaines images ;
  des dégâts **simulés** par des masques, différents de l'usure réelle.
- **Diversité du GAN** quasi nulle (effondrement de modes) et **sur-apprentissage** du PixelCNN.
- **Éthique** : une complétion plausible peut être prise pour la vérité historique. Le projet affiche un avertissement permanent,
  montre toujours l'image abîmée, propose plusieurs versions et présente l'outil comme une aide pour **explorer des hypothèses**,
  jamais pour décider d'une restauration sans artisans ni sources historiques. Les images du dataset ne sont pas redistribuées.
  Coût total ≈ 5-6 h de GPU T4. Détails : `docs/ethique.md`, `docs/model_card.md`.

# 7. Conclusion et perspectives

Les trois méthodes illustrent un **compromis entre fidélité et diversité** : Telea est simple, flou et unique ; le **GAN v2** est
le plus fidèle sur toutes les mesures et le plus rapide, mais ne propose en pratique qu'une seule réponse ; le **VQ-VAE + PixelCNN**
répond le mieux à l'objectif « plusieurs complétions » : ses propositions sont vraiment différentes et, pour l'œil (LPIPS), presque
aussi fidèles que celles du GAN — et même meilleures en « meilleure des 4 » pour les grands trous — au prix d'un PSNR plus faible
et d'un calcul 200 fois plus lent. Le choix de la mesure compte : le PSNR favorise le flou, le LPIPS les textures. Aucune ne prolonge le motif étoilé.

Pistes : (1) **régulariser** le PixelCNN (plus petit, *dropout*) ou l'entraîner sur plus de données ; (2) forcer la diversité du GAN
(perte de diversité, *mode seeking*) ; (3) exploiter la **régularité du zellige** — copier un morceau semblable ailleurs dans l'image,
ou utiliser la période du motif — qui pourrait battre les réseaux sur les petits trous ; (4) travailler en plus haute résolution
et avec de vraies photos de zelliges abîmés ; (5) partir d'un modèle pré-entraîné de grande taille (par exemple de diffusion),
dans la limite des 12 Go.

# Outils utilisés

Calcul sur Kaggle (GPU NVIDIA T4) ; PyTorch pour les modèles, OpenCV pour Telea, scikit-image et LPIPS pour les mesures,
Gradio pour la démonstration ; Git et GitHub pour le suivi du code ; LaTeX pour ce rapport.
Un assistant d'IA a été utilisé comme aide à la programmation et à la rédaction ; les choix expérimentaux,
l'exécution des entraînements et l'analyse des résultats sont les nôtres.

# Références

- A. Telea, « An Image Inpainting Technique Based on the Fast Marching Method », *Journal of Graphics Tools*, 2004.
- P. Isola et al., « Image-to-Image Translation with Conditional Adversarial Networks » (pix2pix, PatchGAN), CVPR 2017.
- T. Miyato et al., « Spectral Normalization for Generative Adversarial Networks », ICLR 2018.
- F. Yu, V. Koltun, « Multi-Scale Context Aggregation by Dilated Convolutions », ICLR 2016.
- A. van den Oord et al., « Neural Discrete Representation Learning » (VQ-VAE), NeurIPS 2017.
- A. van den Oord et al., « Conditional Image Generation with PixelCNN Decoders », NeurIPS 2016.
- R. Zhang et al., « The Unreasonable Effectiveness of Deep Features as a Perceptual Metric » (LPIPS), CVPR 2018.
- Dataset *Moroccan Zellige*, Kaggle (`anassiguedmi/moroccan-zellige`), licence ODbL 1.0 / DbCL 1.0.

*Code, résultats et démo : <https://github.com/ayakorchi1/inpainting-patrimoine>.*
