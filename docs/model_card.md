# Fiche des modèles (model card)

Projet « Restaurer le patrimoine par inpainting » — deux modèles entraînés : **GAN v2** et **VQ-VAE + PixelCNN v1**.
La méthode de référence (OpenCV Telea) n'est pas apprise et n'a pas de fiche.

## 1. Description
| | GAN v2 | VQ-VAE + PixelCNN v1 |
|---|---|---|
| Tâche | compléter la zone effacée d'une photo de zellige (inpainting) | idem, avec plusieurs propositions différentes |
| Entrée | image RGB 128 × 128 trouée + masque (1 = effacé) + bruit | image RGB 128 × 128 + masque |
| Sortie | une image complète ; pixels connus inchangés | N images complètes (N = 4 dans la démo) |
| Architecture | générateur U-Net + 4 blocs résiduels dilatés (1, 2, 4, 8) ; discriminateur PatchGAN 14 × 14 à normalisation spectrale | VQ-VAE (grille 32 × 32, 512 codes de dimension 64) + PixelCNN conditionnel *gated* (12 couches, 128 canaux, branche de contexte dilatée) |
| Paramètres | 10,07 M (générateur) | 0,83 M (VQ-VAE) + 7,0 M (PixelCNN) |
| Fichiers | `gan_v2_meilleur.pt` | `vqvae_v1_vqvae.pt`, `vqvae_v1_pixelcnn.pt` |
| Code | `src/models/gan.py`, `src/train_gan.py` | `src/models/vqvae.py`, `src/models/pixelcnn.py`, `src/train_vqvae.py` |
| Configuration | `configs/gan_v2.yaml` | `configs/vqvae_pixelcnn.yaml` |
| Version | v2 (finale) | v1, tirage à température 0,7 (retenue) |

Les fichiers de poids ne sont pas dans Git : ils restent dans les sorties des notebooks Kaggle (privées).

## 2. Usage prévu
- **Prévu** : visualiser des **hypothèses** de complétion pour une zone manquante de zellige, dans un cadre pédagogique ou de recherche ;
  comparer des méthodes d'inpainting ; démonstration (`demo/app.py`).
- **Hors usage prévu** : décider d'une restauration physique ; produire une « reconstitution » présentée comme historique ;
  retoucher des photos de monuments pour tromper ; traiter des images qui ne sont pas des gros plans de zellige
  (façades entières, autres mosaïques, visages…) ; images en haute résolution (tout est réduit à 128 × 128).

## 3. Données d'entraînement
Dataset Kaggle *Moroccan Zellige* (ODbL 1.0 / DbCL 1.0), **697 images d'entraînement** de vrais zelliges (classe `true`),
réduites en 128 × 128 ; 143 images de validation pour choisir le meilleur modèle ; 143 images de test jamais vues.
Augmentation : retournements et rotations de 90° (le PixelCNN est entraîné sur les 8 symétries).
Trous d'entraînement tirés au hasard : forme centrale, carrée ou irrégulière, 5 à 45 % de l'image.
Détails : [data/README.md](../data/README.md).

## 4. Entraînement
| | GAN v2 | VQ-VAE | PixelCNN |
|---|---|---|---|
| Perte | 100 × L1 dans le trou + hinge adverse | MSE + 0,25 × engagement (dictionnaire EMA) | entropie croisée sur les codes du trou |
| Epochs, batch | 300, 32 | 300, 32 | 100, 64 (modèle gardé : epoch 25) |
| Optimiseur | Adam 2e-4 (β = 0,5 ; 0,999) | Adam 2e-4 | Adam 3e-4, précision mixte |
| Sélection | meilleur SSIM de validation (epoch 290) | meilleur PSNR de reconstruction | plus basse perte de validation |
| Durée, matériel | 40 min, GPU T4 | 7,6 min, T4 | 58 min, T4 |
| Pic mémoire GPU | 2,21 Go | 0,37 Go | 2,63 Go (3,08 Go au tirage) |

## 5. Évaluation
Protocole : 143 images de test × 9 trous fixes (central, carré, irrégulier × 10 / 20 / 40 %, graine 2026), 4 propositions par image.
PSNR dans le trou, SSIM et LPIPS sur l'image entière (proposition 1) ; diversité = écart moyen entre les 4 propositions.

| Méthode | PSNR trou (dB) ↑ | SSIM ↑ | LPIPS ↓ | Diversité (/255) ↑ | Diversité LPIPS ↑ | Temps / proposition | Pic GPU |
|---|---|---|---|---|---|---|---|
| Telea (OpenCV) | 11,90 | 0,784 | 0,249 | 0 | 0 | 11 ms (CPU) | — |
| GAN v2 | **12,73** | **0,818** | **0,124** | 7,2 | 0,005 | **2,4 ms** | 2,2 Go |
| VQ-VAE + PixelCNN, T = 1,0 | 9,17 | 0,748 | 0,142 | **69,9** | 0,092 | 428 ms | 2,8 Go |
| VQ-VAE + PixelCNN, T = 0,7 | 9,38 | 0,754 | 0,151 | 67,1 | **0,104** | 430 ms | 2,8 Go |

Meilleure des 4 (LPIPS) : GAN v2 0,121 ; PixelCNN T = 1,0 0,128 (0,212 contre 0,217 pour le GAN sur les trous de 40 %).
En LPIPS, le GAN v2 est le meilleur sur 7 configurations sur 9 ; le PixelCNN T = 1,0 le rattrape sur les grands trous carrés et centraux.

Par taille de trou (PSNR / SSIM) : GAN v2 12,87 / 0,926 à 10 % → 12,59 / 0,680 à 40 % ;
PixelCNN T = 0,7 : 9,56 / 0,894 → 9,19 / 0,579. LPIPS : GAN v2 0,049 → 0,219 ; PixelCNN T = 1,0 0,069 → 0,230 ; Telea 0,119 → 0,405.

## 6. Limites connues
- **Pas de géométrie** : aucun des deux modèles ne prolonge le motif étoilé ; ils produisent des textures locales plausibles
  (GAN : tesselles arrondies et joints ; PixelCNN : taches de couleurs, aspect « granito »).
- **GAN** : diversité quasi nulle (4 propositions presque identiques) ; raccord visible pour les grands trous.
- **PixelCNN** : sur-apprentissage (perte de validation minimale à l'epoch 25) ; couleurs parfois absentes de l'image ;
  ≈ 430 ms par proposition (1 image à la fois dans la démo : ≈ 950 ms) ; à température trop basse (0,5), proposition parfois uniforme.
- **Résolution** 128 × 128 ; **dégâts simulés** (formes géométriques), différents de l'usure réelle ; performances inconnues
  sur de vraies photos abîmées.
- **Biais** du dataset : photos de style catalogue, styles régionaux et zelliges anciens peu représentés ; filigranes sur certaines images.

## 7. Considérations éthiques
Les sorties sont des **propositions plausibles, pas une reconstitution historique**. La démo affiche cet avertissement en permanence,
montre l'image abîmée et donne plusieurs propositions. Voir [ethique.md](ethique.md).

## 8. Citation et licences
Code : dépôt `ayakorchi1/inpainting-patrimoine`. Données : *Moroccan Zellige* (Kaggle), ODbL 1.0 / DbCL 1.0, images non redistribuées.
LPIPS : Zhang et al., 2018 (AlexNet de torchvision). Licences : [licences.md](licences.md).
