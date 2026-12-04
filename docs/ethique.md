# Réflexion éthique

Ce projet produit des images **inventées** de zelliges abîmés. Même de qualité modeste, ces images posent des questions :
sur la vérité historique, sur les données utilisées, sur l'usage qui pourrait en être fait. Ce document les passe en revue
et dit ce que le projet fait concrètement pour limiter les risques.

## 1. Une restauration plausible n'est pas une restauration vraie
**Le risque.** Un modèle d'inpainting ne « retrouve » rien : la zone effacée est perdue. Il invente un contenu
*vraisemblable* d'après ce qu'il a vu pendant l'entraînement. Si une image complétée circulait sans explication, on pourrait la
prendre pour une photo de l'état d'origine, et même s'en servir pour « restaurer » un vrai mur. On fabriquerait alors un faux
patrimoine : un motif qui n'a jamais existé, présenté comme authentique.

**Ce que montrent nos résultats.** Aucune des trois méthodes ne prolonge vraiment le motif étoilé. Le GAN produit des tesselles
génériques, le PixelCNN des taches de couleurs (aspect « granito »), Telea un flou. Le risque de confusion est donc faible
*aujourd'hui*, mais il grandirait avec un modèle plus puissant, et c'est justement là qu'il serait le plus dangereux.

**Ce que fait le projet.**
- La démo affiche en permanence : *« Ces images sont des propositions plausibles, pas une reconstitution historique. »*
- On montre toujours l'image abîmée à côté des propositions, pour qu'on voie ce qui a été inventé.
- On propose **4** versions, pas une seule : cela rappelle qu'il n'y a pas une « bonne » réponse.
- Le rapport et la fiche du modèle disent clairement que l'outil sert à **explorer des hypothèses**, pas à décider d'une restauration.

**Ce qu'il faudrait en plus pour un vrai usage.** Marquer les images produites (filigrane « image générée » ou métadonnées) ;
faire valider toute restauration physique par des artisans maâlems et des conservateurs, à partir de sources historiques
(photos anciennes, relevés), jamais à partir d'une image générée seule.

## 2. Respect d'un savoir-faire et d'une culture
Le zellige est un artisanat marocain transmis par des maâlems, avec des règles géométriques précises (étoiles à 8, 12, 16 branches,
symétries) et des significations propres à chaque région et époque.
- Un modèle entraîné sur 697 photos ne connaît pas ces règles : il mélange des styles, invente des couleurs hors contexte
  (éclats rouges ou orange observés avec le PixelCNN). Présenter ses sorties comme du « zellige » serait une simplification d'une culture.
- L'outil ne doit pas être vu comme un **remplacement** du travail des artisans, mais au mieux comme une aide pour visualiser
  des hypothèses, utilisée **avec** eux.
- La valeur commerciale du zellige est réelle : générer des motifs « à la manière de » pourrait servir à copier des créations
  sans reconnaître leurs auteurs. Ce projet n'a pas cet objectif et ne génère pas de motifs entiers.

## 3. Données : droits et biais
- **Droits.** Le dataset Kaggle est sous licence ODbL / DbCL, mais les images semblent venir du web (filigranes visibles).
  Les droits de chaque photographe ne sont donc pas garantis. Le projet **ne redistribue pas** les images (exclues de Git),
  cite la source et ne publie que des petites figures d'exemple pour illustrer les résultats. Détails : [licences.md](licences.md).
- **Filigranes.** Un modèle peut apprendre à reproduire un logo présent dans ses données. Nous ne l'avons pas observé,
  mais c'est une limite à surveiller.
- **Biais de représentation.** Les photos sont surtout des zelliges propres, bien éclairés, de style « catalogue ».
  Les styles régionaux, les zelliges anciens et réellement abîmés sont peu ou pas représentés. Le modèle restaure donc mieux
  ce qui ressemble au catalogue, et risque d'« uniformiser » des styles plus rares.
- **Dégâts simulés.** Nos trous sont des formes artificielles (carré, fissures). L'usure réelle (décoloration, éclats, salissures)
  est différente : les chiffres mesurés ne garantissent pas le comportement sur de vraies photos abîmées.

## 4. Usage détourné
- Retouche trompeuse : effacer ou modifier une partie d'une photo de monument (par exemple masquer des dégradations avant une vente
  ou dans un dossier officiel). À 128 × 128 pixels et avec des raccords visibles, nos modèles sont peu adaptés à cela, mais la
  technique est la même que celle des outils grand public.
- Le projet reste un outil de recherche et de démonstration : pas d'API publique permanente, lien de démo temporaire (72 h au plus).

## 5. Coût environnemental
Tout l'entraînement et l'évaluation ont tenu sur un GPU T4 de Kaggle : environ 18 min (GAN v1), 40 min (GAN v2),
2 h 20 (VQ-VAE + PixelCNN), 1 h 52 (test de température) et l'évaluation LPIPS. Soit **environ 5 à 6 heures de GPU** au total,
avec un pic de mémoire de 3,1 Go. C'est très faible comparé aux grands modèles d'images, mais pas nul : on a évité les
réentraînements inutiles (le test de température réutilise les modèles déjà entraînés).

## 6. Transparence
- Code, configurations, résultats chiffrés et figures sont publics dans le dépôt ; les limites sont écrites dans le rapport,
  la fiche du modèle et la démo.
- Les résultats décevants (PixelCNN moins fidèle que Telea, sur-apprentissage, absence de géométrie) sont présentés tels quels,
  sans les cacher.
- Le travail a été réalisé avec l'aide d'un assistant d'IA (Claude) pour le code et la rédaction ; les choix, les exécutions et
  l'analyse ont été vérifiés par l'étudiante. Cette aide doit être déclarée selon les règles de l'établissement.

## En résumé
| Risque | Gravité ici | Ce qu'on fait |
|---|---|---|
| Prendre une proposition pour la vérité historique | moyenne (élevée avec un meilleur modèle) | avertissement permanent, image abîmée visible, 4 propositions |
| Trahir un savoir-faire culturel | moyenne | outil d'hypothèses, pas de remplacement des artisans |
| Droits des images | moyenne | pas de redistribution, source citée |
| Biais du dataset | moyenne | limite documentée (rapport, fiche modèle) |
| Usage trompeur | faible (basse résolution) | démo temporaire, pas d'API publique |
| Coût énergétique | faible | ≈ 5-6 h de GPU T4, pas de réentraînement inutile |
