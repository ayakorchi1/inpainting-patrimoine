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
Ouvrir ensuite http://127.0.0.1:7860. Sur CPU, Telea et le GAN répondent en moins d'une seconde ; le PixelCNN prend 1 à 2 min (trou de 20 %).
Les fichiers `.pt` ne sont **pas** dans Git (trop lourds) : il faut les télécharger depuis la [Release GitHub](https://github.com/ayakorchi1/inpainting-patrimoine/releases/latest) (ou la sortie des notebooks Kaggle).

## Lien permanent : Hugging Face Spaces (sans GPU)
Pour que l'application reste en ligne sans rien lancer :
1. Télécharger les 3 fichiers `.pt` depuis la sortie des notebooks Kaggle (`notebook7bde482be4` et `notebookb233e539a8`).
2. Préparer le dossier à envoyer :
   ```
   python demo/preparer_space.py --modeles DOSSIER_DES_PT
   ```
   Il crée `build/space/` (ignoré par Git) : `app.py`, `README.md` (réglages du Space), `requirements.txt`,
   `demo/atelier.py`, `src/` et `modeles/` (≈ 76 Mo). Aucune image du dataset n'y est copiée.
3. Sur https://huggingface.co : créer un compte, puis **New Space** → SDK **Gradio** → matériel **CPU basic (gratuit)**.
4. Dans le Space : **Files** → **Add file** → **Upload files**, glisser **tout le contenu** de `build/space/`
   (en gardant les dossiers `demo/`, `src/`, `modeles/`), puis **Commit**. Le Space s'installe tout seul (quelques minutes).

Sans GPU (testé sur un PC 4 cœurs) : Telea 3-30 ms, GAN 0,3-0,8 s, **PixelCNN 65 s (trou de 20 %) à 130 s (40 %)**
pour les 4 propositions ; l'offre gratuite de Hugging Face (2 cœurs) est probablement plus lente encore.
L'application choisit donc le GAN par défaut et prévient que le PixelCNN est lent. Pour la soutenance, la démo Kaggle (GPU) reste plus rapide.

## Détails
- Toute image est recadrée au carré central puis réduite en **128 × 128** (taille d'entraînement des modèles).
- Zone abîmée : peinte au pinceau, ou trou automatique (central, carré, fissures) créé par `src/masks.py`,
  le même générateur que les masques de test.
- Même **graine** = mêmes propositions (reproductible).
- Affiché à chaque calcul : temps, taille du trou, diversité entre les 4 propositions (`src/metrics.diversite_trou`).
- Avertissement : ces images sont des propositions plausibles, pas une reconstitution historique.
