# Démo Gradio — « Atelier de restauration de zellige »

Charger une photo de zellige, marquer la zone abîmée, choisir une méthode, obtenir **4 propositions**.

| Méthode | Fichier(s) nécessaire(s) | Comportement |
|---|---|---|
| Telea (OpenCV) | aucun | toujours disponible ; déterministe (4 propositions identiques) |
| GAN v2 | `gan_v2_meilleur.pt` (sortie du notebook 03b) | très rapide, propositions presque identiques |
| VQ-VAE + PixelCNN | `vqvae_v1_vqvae.pt` + `vqvae_v1_pixelcnn.pt` (sortie du notebook 04) | plus lent, propositions variées ; réglage de température |

Une méthode dont le fichier est introuvable est simplement grisée (absente de la liste) : l'application démarre quand même.

## Lancer sur Kaggle (recommandé)
Ouvrir `notebooks/05_demo_gradio.ipynb`, ajouter les entrées indiquées en tête du notebook, GPU + Internet,
exécuter les cellules une par une. La dernière affiche un lien public `https://….gradio.live`.

## Lancer en local
```
pip install -r requirements.txt
python demo/app.py --modeles DOSSIER_DES_PT --exemples data/processed/zellige_128.npz
```
Ouvrir ensuite http://127.0.0.1:7860. Sur CPU, le GAN et Telea sont instantanés ; le PixelCNN prend quelques secondes.
Les fichiers `.pt` ne sont **pas** dans Git (trop lourds) : il faut les télécharger depuis la sortie des notebooks Kaggle.

## Détails
- Toute image est recadrée au carré central puis réduite en **128 × 128** (taille d'entraînement des modèles).
- Zone abîmée : peinte au pinceau, ou trou automatique (central, carré, fissures) créé par `src/masks.py`,
  le même générateur que les masques de test.
- Même **graine** = mêmes propositions (reproductible).
- Affiché à chaque calcul : temps, taille du trou, diversité entre les 4 propositions (`src/metrics.diversite_trou`).
- Avertissement : ces images sont des propositions plausibles, pas une reconstitution historique.
