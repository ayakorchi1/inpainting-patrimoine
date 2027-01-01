# Licences

## Dataset principal : Moroccan Zellige

- **Source :** [anassiguedmi/moroccan-zellige](https://www.kaggle.com/datasets/anassiguedmi/moroccan-zellige) (Kaggle)
- **Licence de la base de données :** [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/)
- **Licence du contenu :** [Database Contents License (DbCL) 1.0](https://opendatacommons.org/licenses/dbcl/1-0/)

Ces deux licences viennent d'Open Data Commons. Elles autorisent l'usage à condition de citer la source.

### Réserve
Les images semblent provenir du web, car des filigranes sont visibles sur certaines.
L'auteur du dataset n'est probablement pas l'auteur de chaque photo.
Les droits sur chaque image prise individuellement ne sont donc **pas garantis**.

### Ce que nous faisons
- Les images ne sont **pas redistribuées** dans ce dépôt (`data/raw/` et `data/processed/` sont exclus de Git).
- Chacun les télécharge depuis Kaggle avec `data/download.py`.
- La source est citée ici, dans `data/README.md` et dans le rapport.

## Images complémentaires
Aucune image extérieure au dataset Kaggle n'a été utilisée pour l'entraînement ni pour l'évaluation.
Les figures de `results/` montrent uniquement des images de test du dataset, en petite taille, à titre d'illustration.
Si une photo personnelle est chargée dans la démo, elle n'est ni enregistrée ni réutilisée.

## Logiciels et modèles pré-entraînés
| Outil | Usage dans le projet | Licence |
|---|---|---|
| PyTorch / torchvision | modèles, entraînement | BSD-3-Clause |
| OpenCV | baseline Telea / Navier-Stokes | Apache 2.0 |
| scikit-image | SSIM | BSD-3-Clause |
| NumPy, pandas, Matplotlib | calculs, tableaux, figures | BSD-3-Clause / BSD-3-Clause / PSF (compatible BSD) |
| `lpips` (Zhang et al., 2018) | mesure LPIPS | BSD-2-Clause |
| Poids AlexNet (torchvision, entraîné sur ImageNet) | réseau utilisé par LPIPS, seulement pour mesurer | BSD-3-Clause (code) ; poids fournis par torchvision |
| Gradio | démo | Apache 2.0 |

Aucun modèle génératif pré-entraîné n'est utilisé : le GAN, le VQ-VAE et le PixelCNN sont entraînés de zéro sur les 697 images d'entraînement.

## Code du projet
Le code de ce dépôt (`src/`, `notebooks/`, `demo/`) est écrit pour ce projet. Les modèles entraînés (`*.pt`) ne sont pas dans Git ;
les 3 modèles utilisés par la démo sont publiés dans la [Release GitHub](https://github.com/ayakorchi1/inpainting-patrimoine/releases/latest), sans aucune image du dataset.
