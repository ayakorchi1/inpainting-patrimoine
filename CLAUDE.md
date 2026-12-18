# Restaurer le patrimoine par inpainting

Projet étudiant au nom de **KORCHI Aya, BELBIAD Meryem Marjana, AZOUGAGH Younes** (rapport, README, diaporama). L'utilisatrice (Aya) débute : expliquer chaque action en français, simplement.
Environnement local : Windows + PowerShell.

## Règle
- **Après chaque étape, mettre à jour `docs/explications.md`** (carnet de préparation à la soutenance : ce qu'on a fait,
  pourquoi, notions clés sans jargon, résultats et interprétation, 3 questions probables du jury avec réponses).

## Objectif
À partir d'une image de zellige abîmée, proposer **plusieurs complétions cohérentes** de la zone manquante.

## Exigences du guide
- Comparer 3 méthodes : **OpenCV simple** (Telea / NS), **GAN**, **VQ-VAE + PixelCNN**.
- Étudier l'effet de la **taille du trou**.
- Évaluation chiffrée : **PSNR, SSIM, LPIPS, diversité, temps, mémoire GPU** + exemples visuels.
- Tout doit tourner sur **Kaggle/Colab avec 12 Go de VRAM max**.
- Démo **Gradio** : charger une image, marquer une zone, obtenir **4 propositions**.
- Rapport de 6-8 pages ; soutenance de 10 min.
- `docs/` : licences, fiche du modèle (model card), réflexion éthique.
- Dépôt organisé : `README.md`, `notebooks/`, `src/`, `configs/`, `data/`, `results/`, `demo/`, `report/`, `docs/`.
- **Pas de données ni de modèles lourds dans Git** (`data/raw/`, `data/processed/`, `*.pt`, `*.pth`, `*.ckpt` sont ignorés).
- Commits réguliers avec des messages précis.

## Données
- Dataset Kaggle `anassiguedmi/moroccan-zellige` : 1 560 images 256×256.
- On garde seulement les **983 images `true`** (vrais zelliges).
- Découpage d'origine conservé : **697 train / 143 validation / 143 test**.
- Redimensionnement en **128×128** (bicubique, RGB).
- Masques de test fixes (graine **2026**) : `central`, `carre`, `irregulier` × **10 / 20 / 40 %** → 9 jeux.
- Convention des masques : `uint8`, **1 = pixel effacé**, 0 = pixel connu.
- Détails : `data/README.md`.

## Organisation du code
- Les entraînements tournent sur **Kaggle (GPU)**.
- Le code réutilisable est dans `src/` ; les notebooks l'importent (ne pas dupliquer le code dans les notebooks).
  - `src/masks.py` : `masque_central`, `masque_carre`, `masque_irregulier`, `creer_masque`, `masque_aleatoire` (entraînement : type au hasard, taille 5-45 %).
  - `src/metrics.py` : `psnr_trou` (PSNR sur les pixels du trou uniquement), `ssim_img`, `diversite_trou` (écart moyen entre propositions dans le trou, échelle 0-255).
  - `src/data.py` : `ZelligeDataset` (npz → [-1, 1], augmentation flips/rot90 sur train seulement, masque aléatoire neuf à chaque appel ou masques fixes), `trouver_npz`, `vers_tenseur`, `vers_uint8`.
  - `src/models/gan.py` : `Generateur` (U-Net compact, entrée 5 canaux = image trouée + masque + bruit, sortie tanh composée avec les pixels connus ; option `dilatation=True` (v2) = blocs résiduels dilatés au niveau 16×16, créés en dernier et seulement si activés → la v1 reste strictement identique), `Discriminateur` (PatchGAN 14×14, normalisation spectrale, entrée image + masque), `creer_generateur(cfg["modele"])`.
  - `src/train_gan.py` : `entrainer(config, npz)` (L1 trou × 100 + hinge ; éval PSNR/SSIM val toutes les 10 epochs, masque central 20 % fixe), `charger_generateur(pt)`, `completer`, `generer`. Options de config facultatives : `experience` (nom dans les fichiers produits ; absent = noms d'origine v1 `gan_meilleur.pt`, `historique_gan.csv`, `memoire_gpu.json`) et `evaluation.critere_selection` (`psnr` par défaut, ou `ssim`).
- `configs/` : un fichier YAML d'hyperparamètres par expérience (`gan.yaml` = v1, à ne pas modifier ; `gan_v2.yaml`).
- **Ne jamais changer le comportement d'une version déjà entraînée** : toute nouveauté passe par une option désactivée par défaut + une nouvelle config.
- Sorties d'entraînement (`.pt`, CSV, JSON mémoire GPU) écrites dans `/kaggle/working`, **jamais dans Git**. Seuls les CSV/PNG légers sont recopiés à la main dans `results/`.
- Les notebooks Kaggle commencent par `git clone` du dépôt + `sys.path`, puis `trouver_npz` pour localiser les données dans `/kaggle/input`.
- `data/download.py` : téléchargement via l'API Kaggle.
- Tests locaux : PyTorch n'est pas installé sur le PC ; tester sur CPU avec de fausses données (une itération), sans lancer l'entraînement complet.

## Déjà fait
- `notebooks/01_exploration_preparation.ipynb` : exploration, sélection des 983 `true`, redimensionnement 128×128, masques de test.
- `notebooks/02_baseline_opencv.ipynb` : baseline OpenCV Telea/NS. PSNR dans le trou ≈ 12 dB ; SSIM 0,91 → 0,61 de 10 % à 40 % de trou. Résultats dans `results/`.
- `notebooks/03_gan.ipynb` : **GAN v1 entraîné** (150 epochs, 18 min, pic GPU 2,03 Go, meilleur modèle epoch 110). PSNR +0,47 dB en moyenne vs Telea (9/9 configs), SSIM légèrement meilleur, 1,9 ms/image. Diversité faible (7-10/255) : propositions presque identiques. Visuel : bonne texture et bonnes couleurs, mais quadrillage, pas d'étoiles, raccord visible. Fichiers : `results/*_v1.*`.
- Convention : les résultats d'une version de modèle sont suffixés `_vN` dans `results/` (ex. `resultats_gan_v1.csv`, `memoire_gpu_gan_v1.json`). Les fichiers enregistrés depuis le navigateur peuvent arriver avec une extension `.txt` : vérifier l'extension et le contenu.

- `notebooks/03b_gan_v2.ipynb` : **GAN v2 entraîné** (Kaggle, T4, 300 epochs, 40 min, pic GPU 2,21 Go, meilleur modèle epoch 290 sur SSIM val 0,849). Config `configs/gan_v2.yaml` : dilatations [1, 2, 4, 8], `experience: gan_v2`. G = 10,07 M paramètres. Moyennes test : PSNR 12,73 dB (v1 12,37, Telea 11,90), SSIM 0,818 (v1 0,793), meilleure que v1 sur 9/9 configs ; gain SSIM ×4 plus grand à 40 % qu'à 10 %. Diversité 7,2 (v1 8,1), en baisse pour les grands trous (5-6 à 40 %). 2,4 ms/image. Visuel : vraies tesselles arrondies + joints (plus de grain), mais motif générique (pas la suite du motif étoilé), raccord visible à 40 %, 4 propositions quasi identiques. SSIM val plafonne après l'epoch 250 → **v2 = version finale du GAN**. Fichiers : `results/*_v2.*`, `comparaison_telea_gan_v1_v2.csv`, `gan_comparaison_v1_v2.png`. Le modèle `gan_v2_meilleur.pt` reste dans la sortie du notebook Kaggle (à ajouter en entrée pour la démo).
- Kaggle : les données (`zellige_128.npz`, `masques_test_128.npz`) s'ajoutent via **Add Input → Your Work → Notebook → `01_exploration_donnees`**.

- **VQ-VAE + PixelCNN v1 entraîné** (Kaggle notebook `notebookb233e539a8`, version 2, T4, 2 h 20 au total ; `notebooks/04_vqvae_pixelcnn.ipynb`, `configs/vqvae_pixelcnn.yaml`, `experience: vqvae_v1`).
  - VQ-VAE : 7,6 min, reconstruction val PSNR 20,8 dB / SSIM 0,842, 512/512 codes utilisés, 0,37 Go.
  - PixelCNN : 58 min, **sur-apprentissage** : perte val minimale à l'epoch 25 (4,66 ≈ 100 codes plausibles/case), puis remonte à 5,50 (train 3,03). 2,63 Go.
  - Test (moyennes 9 configs) : PSNR 9,18 dB (Telea 11,90, GAN v2 12,73), SSIM 0,748, **diversité 69,9/255** (GAN v2 7,2), en hausse avec la taille du trou ; ≈ 850 ms/proposition (160-560 ms central, ≈ 1 100 ms carré/irrégulier car union des cases sur le batch) ; pic 3,08 Go.
  - Visuel : 4 propositions vraiment différentes, meilleurs raccords sur trous irréguliers, mais aspect « granito » (éclats colorés, aucune géométrie), couleurs parfois hors contexte.
  - Piste v2 sans réentraînement : baisser la température (0,7 / 0,5) en rechargeant les modèles de la sortie Kaggle du notebook 04.
  - **04b température terminé** (Kaggle `ayakorchi/04b-vqvae-temperature`, 1 h 52, pic 2,76 Go) : moyennes PSNR / SSIM / diversité / ms — T 1,0 : 9,17 / 0,748 / 69,9 / 428 ; T 0,7 : 9,38 / 0,754 / 67,1 / 430 ; T 0,5 : 9,37 / 0,757 / 62,2 / 429. Effet petit ; visuel : taches plus grandes et couleurs plus proches du contexte quand T baisse, une proposition presque uniforme à 0,5, jamais de géométrie. **T = 0,7 retenu** (défaut de la démo). `rapide` = mêmes chiffres que v1 et 2× plus rapide. Fichiers `results/*vqvae_temperature*`.
  - `notebooks/04b_vqvae_temperature.ipynb` : T = 1,0 / 0,7 / 0,5, `completer(..., rapide=True)` (option ajoutée, défaut False = comportement v1 identique ; ne calcule que les images concernées par chaque case, ≈ 2× plus rapide sur masques non centrés). Entrées Kaggle : `01_exploration_donnees` + `notebookb233e539a8` (modèles). Produit `resultats_vqvae_temperature.csv`, `comparaison_vqvae_temperature.csv`, `memoire_gpu_vqvae_temperature.json`, `vqvae_temperature_compromis.png`, `vqvae_temperature_propositions.png`, et `propositions_vqvae_t10/t07/t05.npz` (restent sur Kaggle).
  - Fichiers : `results/*vqvae*_v1.*`, `pixelcnn_courbes_v1.png`, `comparaison_telea_gan_v2_vqvae_v1.csv`. Modèles et `propositions_vqvae_v1.npz` restent sur Kaggle.
  - `src/models/vqvae.py` : `VQVAE` (128×128 → grille 32×32, K = 512 codes, D = 64, dictionnaire EMA + relance des codes morts, 0,83 M param.), `encoder`, `decoder`, `creer_vqvae(cfg["vqvae"])`.
  - `src/models/pixelcnn.py` : `PixelCNNConditionnel` (gated, 2 piles, sans angle mort, 12 couches, 128 canaux) + branche `contexte` non causale (codes connus, code K = « inconnu », blocs dilatés) ; `logits(codes, c)` causal → on peut ne calculer que les lignes 0..i. Causalité vérifiée par gradients.
  - `src/train_vqvae.py` : `entrainer_vqvae` (MSE + 0,25 × engagement, sélection PSNR reconstruction val), `entrainer_pixelcnn` (codes de 697 × 8 symétries, banque de 20 000 masques aléatoires, `masque_latent` = max-pool 4 + marge 1 case, entropie croisée dans le trou, AMP, sélection perte val), `charger_modeles(dossier, exp)`, `completer(vq, pcnn, X, masques, graine, n_propositions)` → (n_prop, N, H, W, 3) (pré-remplissage Telea, tirage case par case, composition pixels connus).
  - Le notebook enregistre aussi `propositions_vqvae_v1.npz` (toutes les propositions test) pour calculer LPIPS plus tard sans refaire le tirage.
  - Tests CPU : environnement temporaire avec torch CPU ; la complétion est très lente sur CPU (réduire canaux/couches et la taille des trous pour tester).

- **Démo Gradio lancée sur Kaggle (4/12/2026) : fonctionne avec les vrais modèles** (3 méthodes, 143 exemples ; lien local 127.0.0.1 inutilisable, ouvrir le lien `gradio.live`). Notebook Kaggle créé par import de `05_demo_gradio.ipynb`.
  - `demo/app.py` : `preparer_image` (carré central → 128×128), `masque_depuis_calques` (pinceau Gradio → masque, même recadrage), `Modeles(dossiers)` (cherche `gan_v2_meilleur.pt`, `vqvae_v1_vqvae.pt`, `vqvae_v1_pixelcnn.pt` ; méthode absente = retirée de la liste), `proposer(modeles, img, m, methode, graine, temperature)` → 4 images + ms (Telea ×4 identiques ; GAN graines `graine*4+k` ; VQ `rapide=True`), `zone_preset` (trous du protocole via `creer_masque`), `creer_interface(modeles, exemples)`. Lancement : `python demo/app.py --modeles DOSSIER --exemples zellige_128.npz [--partager]`.
  - `notebooks/05_demo_gradio.ipynb` : entrées `01_exploration_donnees` + `notebook7bde482be4` (GAN v2) + `notebookb233e539a8` (VQ) ; GPU + Internet ; cellules une par une ; `launch(share=True, debug=True)`.
  - Testé avec Gradio 6.33 (fastapi 0.165 plantait avec opentelemetry-api 1.46 → épinglé `<1.46` dans l'environnement de test).
  - Maquette HTML (artifact) : https://claude.ai/artifact/CBVZSBepQD9kwwnzHzaecF (propositions simulées).
- Idées discutées avec l'étudiante (non commencées) : mesure « meilleure des 4 » (best-of-4 PSNR/SSIM, sans nouveau tirage) et méthode bonus « copie de motif » (exemplar / périodicité) pour avoir une proposition très proche de l'original.

- **LPIPS + comparaison finale terminés** (`notebooks/06_lpips_comparaison_finale.ipynb`, Kaggle `ayakorchi/06-lpips-comparaison-finale`, entrées 01 + GAN v2 + 04b ; `src/metrics.py` : `creer_lpips`, `lpips_lot`, `diversite_lpips` ; LPIPS AlexNet image entière, proposition 1). Moyennes LPIPS / meilleure des 4 / diversité LPIPS : Telea 0,249 / 0,249 / 0 ; GAN v2 0,124 / 0,121 / 0,005 ; PixelCNN T1,0 0,142 / 0,128 / 0,092 ; T0,7 0,151 / 0,133 / 0,104. GAN meilleur 7/9 configs ; PixelCNN T1,0 rattrape à 40 % carré/central et sa meilleure des 4 bat le GAN à 40 % (0,212 vs 0,217). LPIPS inverse le verdict PSNR Telea vs PixelCNN (flou récompensé par le PSNR). Fichiers `results/resultats_lpips.csv`, `comparaison_finale*.csv`, `lpips_taille_trou.png`, `compromis_final.png`.
- **Documents finaux écrits** : `README.md`, `docs/ethique.md`, `docs/model_card.md`, `docs/licences.md` complété, **`report/rapport.tex` → `report/rapport.pdf`** (rapport officiel LaTeX : page de titre, résumé, table des matières + 7 pages ; auteurs KORCHI Aya, BELBIAD Meryem Marjana, AZOUGAGH Younes ; compilé avec Tectonic `tectonic -X compile report/rapport.tex` ou Overleaf ; figures lues dans `../results/`). `report/rapport.md` = même contenu en Markdown (`python report/construire_pdf.py` → `rapport_simple.pdf`, non suivi).
- **Version Hugging Face Spaces préparée (13/12/2026)** : `demo/preparer_space.py --modeles DOSSIER` → `build/space/` (non suivi : app.py, README avec réglages SDK gradio 6.33.0, requirements torch CPU, demo/atelier.py = copie de demo/app.py, src/, modeles/ avec les 3 .pt, aucune image du dataset). Testé en local sur CPU (venv temporaire, torch 2.15 CPU, gradio 6.33) : Telea 3-30 ms, GAN 0,3-0,8 s, PixelCNN 65 s (20 %) à 130 s (40 %) pour 4 propositions. `demo/app.py` : sur CPU, méthode par défaut = GAN v2 et message « PixelCNN lent » (sur GPU, rien ne change). Compte HF `ayakorchi` créé et connecté (hf auth login, venv temporaire). **Blocage (13/12/2026) : HF refuse de créer un Space Gradio gratuit (402 : « hosting Gradio and Docker Spaces on free cpu-basic requires a PRO subscription » ; seuls les Spaces statiques sont gratuits).** Décision en attente de l'étudiante (PRO payant, version statique dans le navigateur, ou rester sur Kaggle).
- **Guide d'étude** : `docs/guide_projet.tex` → `docs/guide_projet.pdf` (13 pages, français simple, toutes les étapes, plan à 3, Q/R jury, dictionnaire ; `tectonic -X compile docs/guide_projet.tex`).
- Kaggle : une session interactive (démo 05) ouverte bloque les calculs lancés par l'API (« Queued ») → arrêter la démo avant.

## À faire
- **Diaporama de soutenance fait** (https://claude.ai/artifact/TY9m8fPbfJoFtxT6DHuVfn, 14 diapositives + notes ; checklist jour J dans `docs/explications.md` §9). Couverture remplie (3 noms, décembre 2026). Reste : répéter, relancer la démo (notebook 05) le jour J.
- **Version PowerPoint** : `report/soutenance.pptx` (14 diapositives, notes de l'orateur, graphiques natifs, 2,9 Mo ; généré par un script pptxgenjs hors dépôt).
- **Explication du diaporama + script oral** : `docs/explication_diaporama.tex` → `.pdf` (15 pages, une page par diapositive avec le texte à dire en bas ; images `docs/diapos/s01-s14.jpg`).
- `docs/presentation_projet_et_application.pdf` ajouté au dépôt (document de présentation écrit avant LPIPS, au nom d'Aya Korchi seule).
- Optionnel, non commencé : méthode bonus « copie de motif », GAN plus varié.
