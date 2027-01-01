# Restaurer le patrimoine par inpainting : le zellige marocain

**Auteurs :** KORCHI Aya, BELBIAD Meryem Marjana, AZOUGAGH Younes — décembre 2026

**Code sur GitHub :** <https://github.com/ayakorchi1/inpainting-patrimoine>

**Modèles entraînés (3 fichiers `.pt`) :** [à télécharger dans la Release](https://github.com/ayakorchi1/inpainting-patrimoine/releases/latest), puis à mettre dans un dossier `modeles/`

À partir d'une photo de zellige abîmée, proposer **plusieurs complétions plausibles** de la zone manquante,
et comparer trois familles de méthodes : un algorithme classique (**OpenCV Telea**), un **GAN**, et un modèle
**VQ-VAE + PixelCNN**. Tout tourne sur un GPU Kaggle (T4) avec moins de 12 Go de mémoire.

> ⚠️ Les images produites sont des **propositions plausibles, pas une reconstitution historique**.
> Voir [docs/ethique.md](docs/ethique.md).

## Résultats en bref
143 images de test × 9 types de trous (central, carré, irrégulier × 10 / 20 / 40 %), 4 propositions par image.
Moyennes sur les 9 configurations :

| Méthode | PSNR trou (dB) ↑ | SSIM ↑ | LPIPS ↓ | Diversité (/255) ↑ | Diversité LPIPS ↑ | Temps / proposition | Pic GPU |
|---|---|---|---|---|---|---|---|
| Telea (OpenCV) | 11,90 | 0,784 | 0,249 | 0 | 0 | 11 ms (CPU) | — |
| GAN v2 | **12,73** | **0,818** | **0,124** | 7,2 | 0,005 | **2,4 ms** | 2,2 Go |
| VQ-VAE + PixelCNN, T = 1,0 | 9,17 | 0,748 | 0,142 | **69,9** | 0,092 | 428 ms | 2,8 Go |
| VQ-VAE + PixelCNN, T = 0,7 | 9,38 | 0,754 | 0,151 | 67,1 | **0,104** | 430 ms | 2,8 Go |

↑ = plus haut est mieux, ↓ = plus bas est mieux. Tableau complet : `results/comparaison_finale.csv`.

![Compromis fidélité / diversité](results/compromis_final.png)

**À retenir :** le **GAN v2** est le plus fidèle mais ses 4 propositions sont presque identiques ;
le **PixelCNN** donne 4 propositions vraiment différentes, mauvaises en PSNR mais presque aussi fidèles que le GAN pour l'œil (LPIPS), avec un aspect « granito » et aucune géométrie ;
**Telea** est une bonne référence floue, sans aucune diversité. C'est un **compromis fidélité / diversité**.
Aucune méthode ne prolonge le motif étoilé : la zone effacée est perdue, les modèles inventent.

## Organisation du dépôt
| Dossier | Contenu |
|---|---|
| `notebooks/` | les étapes, dans l'ordre (à lancer sur Kaggle) |
| `src/` | le code réutilisable (masques, mesures, données, modèles, entraînement) |
| `configs/` | un fichier YAML d'hyperparamètres par expérience |
| `data/` | téléchargement et description des données ([data/README.md](data/README.md)) ; les images ne sont pas dans Git |
| `results/` | chiffres (CSV, JSON) et figures (PNG) de chaque étape |
| `demo/` | l'application Gradio ([demo/README.md](demo/README.md)) |
| `report/` | le rapport |
| `docs/` | licences, fiche du modèle, éthique, carnet de soutenance |

## Les notebooks
| Notebook | Rôle | Durée (GPU T4) |
|---|---|---|
| `01_exploration_preparation` | sélection des 983 vrais zelliges, 128 × 128, masques de test fixes (graine 2026) | quelques min |
| `02_baseline_opencv` | Telea et Navier-Stokes | < 1 min |
| `03_gan` | GAN v1 (U-Net + PatchGAN) | 18 min |
| `03b_gan_v2` | GAN v2 (blocs dilatés), version finale du GAN | 40 min |
| `04_vqvae_pixelcnn` | VQ-VAE puis PixelCNN conditionnel | 2 h 20 |
| `04b_vqvae_temperature` | effet de la température du tirage (sans réentraînement) | 1 h 52 |
| `05_demo_gradio` | lance la démo avec un lien public | — |
| `06_lpips_comparaison_finale` | LPIPS, « meilleure des 4 », tableau final | ~ 15 min |

## Reproduire
1. **Données** : sur Kaggle, ajouter le dataset `anassiguedmi/moroccan-zellige`, puis lancer `01` ; en local : `python data/download.py`
   (clé API Kaggle nécessaire, voir [data/README.md](data/README.md)).
2. **Chaque notebook** commence par `git clone` de ce dépôt et retrouve tout seul ses fichiers d'entrée dans `/kaggle/input`.
   Les entrées à ajouter (Add Input → Your Work → Notebook) sont écrites en tête de chaque notebook.
   Activer **GPU** et **Internet**.
3. Les modèles (`*.pt`) et les gros fichiers ne sont **jamais dans Git** : les 3 modèles de la démo sont dans la [Release](https://github.com/ayakorchi1/inpainting-patrimoine/releases/latest), le reste dans les sorties Kaggle.
   Seuls les petits CSV / JSON / PNG sont recopiés dans `results/`.
4. **Démo** : notebook `05_demo_gradio` (Kaggle) ou `python demo/app.py --modeles modeles` en local (avec les 3 fichiers de la Release).

Dépendances : [requirements.txt](requirements.txt) (PyTorch, OpenCV, scikit-image, lpips, Gradio…).

## Documents
- [Rapport](report/) · [Fiche du modèle](docs/model_card.md) · [Réflexion éthique](docs/ethique.md) · [Licences](docs/licences.md)
- [Carnet d'explications](docs/explications.md) : chaque étape expliquée simplement, avec les questions probables du jury.

## Données et licences
Dataset [Moroccan Zellige](https://www.kaggle.com/datasets/anassiguedmi/moroccan-zellige) (ODbL 1.0 / DbCL 1.0).
Les images ne sont pas redistribuées ici. Détails et réserves : [docs/licences.md](docs/licences.md).

Projet étudiant de KORCHI Aya, BELBIAD Meryem Marjana et AZOUGAGH Younes, réalisé avec l'aide d'un assistant d'IA (Claude) pour le code et la rédaction.
