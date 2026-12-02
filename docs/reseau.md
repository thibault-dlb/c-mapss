# Réseau CNN 1D + GRU, perte, protocole et interface d'entraînement

Étape de préparation terminée le 2026-11-10. **Entraînement complet fait le 2026-12-01** : RMSE de test 19,29 contre 21,67 pour la baseline (voir « Résultats de l'entraînement complet »). Les sections sur le protocole et les essais courts décrivent la préparation d'origine. Code : `cmapss/model.py`, `cmapss/train.py`, `cmapss/search.py` ; script : `scripts/train.py` ; interface : `viz/entrainement/` ; tests : `tests/test_model.py`, `tests/test_train.py`, `tests/test_search.py`.

**Règle** : aucun entraînement (même court) n'est lancé sans l'accord explicite de l'utilisateur. Le périphérique par défaut est le **CPU de ce portable** (multi-threading) ; CUDA n'est utilisé que par `--device cuda`, sur décision de l'utilisateur seul.

## Réseau (`cmapss/model.py`)

Entrée : une fenêtre `(30 cycles, 20 valeurs)` (17 capteurs normalisés + 3 réglages ; 17 valeurs sans `s6`, `s10`, `s16`).

| Couche | Rôle | Paramètres |
|---|---|---|
| Convolution 1 (Conv1d, noyau 5, 32 canaux) + BatchNorm + ReLU | repère des motifs courts dans le temps | 3 296 |
| Convolution 2 (64 canaux) + BatchNorm + ReLU | combine les motifs | 10 432 |
| GRU (64 unités), dernier état | suit l'évolution sur la fenêtre | 24 960 |
| Tête RUL (Linear 64 → 1) | durée restante, divisée par le plafond | 65 |
| Tête régime (Linear 64 → 1) | logit : « HPC seul » contre « deux modes » | 65 |
| **Total** | | **38 818** |

Petit modèle volontairement (709 moteurs d'entraînement). La **structure** est fixe pendant l'apprentissage ; ce qui évolue, ce sont les poids et les activations, mesurés dans le journal.

## Perte

`perte = MSE(RUL / 150, cible / 150) + λ · BCE(régime)`.

- La RUL est plafonnée (150 par défaut, choix de la baseline ; le plafond fait partie de la recherche) puis divisée par ce plafond : une MSE de 0,03 correspond environ à un RMSE de 26 cycles. **λ doit donc rester petit** pour que la tête régime ne domine pas la perte ; λ fait partie de la recherche (`{0 ; 0,05 ; 0,2}`).
- Le RMSE et le score PHM08 restent mesurés en cycles, contre la **vraie RUL non plafonnée**, sur les fenêtres de validation de vraie RUL 6 à 195 (comme la baseline : comparable).

## Protocole (`scripts/train.py`)

L'essai de 12 époques a montré un surapprentissage dès l'époque 3 (voir plus bas). Le protocole commence donc par une **recherche d'hyperparamètres** large (régularisation, taille du réseau, taux d'apprentissage...), voulue longue : le portable peut tourner des heures ; CUDA n'est envisagé que si l'utilisateur le décide.

| Étape | Commande | Contenu | Entraînements (par défaut) |
|---|---|---|---|
| Essai | `--smoke [--epochs 3] [--preset NOM] [--set dropout=0.3,lr=0.003]` | pli 0, graine 0, journal pour l'interface | 1 |
| **R. Recherche** | `--search [--search-n 60] [--top 8]` | phase 1 « tri » : 6 réglages nommés + 60 tirés au hasard sur les plis 0 et 1 ; phase 2 « confirmation » : les 8 meilleurs (et « aucune ») sur les plis 2, 3 et 4 ; classement sur les 5 plis, **comparé pli par pli à « aucune »** | 132 + jusqu'à 27 |
| B. Validation croisée | `--cv [--preset rNNN]` | meilleur réglage de R, 5 plis × 5 graines (les 5 de la graine 0 sont repris de R) | 20 de plus |
| C. Final | `--final` | tout l'entraînement (scaler « full »), nombre d'époques = médiane des meilleures époques de B, 5 graines, **test évalué une seule fois par graine** ; moyenne des 5 prédictions aussi | 5 |

**Paramètres cherchés** (`cmapss/search.py`, `SPACE`) : dropout `{0 ; 0,1 ; 0,2 ; 0,3 ; 0,5}`, bruit gaussien sur les entrées `{0 ; 0,05 ; 0,1 ; 0,2}`, décroissance des poids (AdamW) `{0 ; 1e-3 ; 1e-2 ; 1e-1}`, taille du réseau `{petit 16/32 canaux et 32 unités ; moyen 32/64 et 64 ; grand 64/128 et 128}`, noyau des convolutions `{3 ; 5 ; 7}`, taux d'apprentissage `{3e-4 ; 1e-3 ; 3e-3}`, taille des lots `{128 ; 256 ; 512}`, poids λ de la tête régime `{0 ; 0,05 ; 0,2}`, plafond de RUL `{125 ; 150 ; 175}`.
**Réglages nommés** (toujours testés) : `aucune` (le réseau de l'essai, référence), `dropout` (0,3), `bruit` (0,1), `poids` (décroissance 1e-2), `petit`, `combinee` (dropout 0,3 + bruit 0,1 + décroissance 1e-2).

- Le tirage est **reproductible** (graine 0, `--search-seed`), sans doublon, et les N premiers réglages ne changent pas si on augmente N. Les réglages tirés sont enregistrés dans les résultats sous les identifiants `r001`, `r002`...
- Le choix se fait sur le RMSE de validation moyen. Si d'autres réglages sont à moins d'une erreur-type du meilleur, le script le dit (une seule graine : ils sont alors indiscernables).
- **`--dry-run`** n'entraîne rien : il affiche le plan (réglages tirés, nombre d'entraînements, durée estimée). À utiliser avant tout lancement.
- Adam (ou AdamW si décroissance des poids), écrêtage de gradient à 1, **arrêt précoce** sur le RMSE de validation (patience 8, 50 époques maximum), meilleurs poids restaurés. Un contrôle (`check`) vérifie que le modèle restauré redonne bien le RMSE de la meilleure époque.
- Graines : `torch`, `numpy` et ordre des lots dépendent de la graine ; `cudnn.deterministic` si CUDA. Deux exécutions sur CPU avec la même graine donnent les mêmes pertes (testé) ; **CPU et GPU ne donneraient pas des nombres identiques**.
- Résultats run par run dans `data/processed/train_results.json` (ignoré par Git) ; un run déjà fait est sauté (**reprise possible** après une interruption, il suffit de relancer la même commande).
- Options de parallélisme : `--workers K` entraînements en parallèle, `--threads N` threads par entraînement. Défaut sur CPU : 4 × 2 threads. **Défaut sur GPU (`--device cuda`) : 1 entraînement à la fois avec tous les threads** (mesuré le plus rapide, voir plus bas).
- **Sur GPU, le pas d'entraînement est capturé dans un CUDA Graph** (`cmapss/train.py`, classe `_GraphStep`) : avant, arrière et écrêtage du gradient en un seul lancement par lot, Adam fusionné (`fused=True`) hors du graphe. Le réseau est trop petit pour occuper le GPU avec des dizaines de petits noyaux par lot : sans graphe, 4 processus se partageaient le GPU à tour de rôle (« 99 % d'utilisation » pour 126 W sur 215 W). Conséquences : le dernier lot incomplet de chaque époque est abandonné (au plus `batch_size - 1` fenêtres sur plus de 100 000, tirées au hasard à chaque époque) ; `train_run(..., graph=False)` redonne la boucle ordinaire. Le journal `meta` porte `graph: true/false`.
- `--journal` (étapes B et C) écrit le journal du pli 0, graine 0 (ou de la graine 0 en final) dans `viz/entrainement/journal.jsonl` ; le tableau de bord affiche le réglage utilisé.


### Débit mesuré sur ce portable (8 cœurs logiques, 31,7 Go de RAM)

Mesures faites avec de vrais entraînements de 3 époques (pli 0, 112 708 fenêtres d'entraînement) :

| Configuration | Durée d'une époque par entraînement | Débit global (équivalent époques) |
|---|---|---|
| 1 entraînement × 8 threads | 15,7 s | 15,7 s par époque |
| 4 en parallèle × 2 threads | 27,5 s | **6,9 s par époque** |
| 8 en parallèle × 1 thread | 53 s | 6,6 s par époque |

Le parallélisme donne donc environ **2,3 fois** le débit d'un seul entraînement sur 8 threads ; 4 × 2 est retenu (presque aussi rapide que 8 × 1, moins de mémoire, machine restée utilisable).

### Campagne d'amélioration du 2026-12-01 (plis 0 et 1, graines 0 et 1, 4 entraînements par variante)

La première recherche (71 entraînements, arrêtée à la 3e génération, résultats dans `data/processed/train_results_recherche1_20261201.json`) plafonnait au niveau de la baseline : meilleur réglage `g01-07` (petit réseau, lr 0,003, lot 128) à 23,62 contre 23,60 pour la baseline sur les mêmes plis, meilleure époque à 2 à 5. Trois leviers ont été ajoutés à `cmapss/train.py` (désactivés par défaut) puis mesurés à partir de `g01-07` :

| Variante (historique de 30 cycles) | RMSE validation | Moyenne de 2 graines |
|---|---|---|
| référence `g01-07` | 23,59 | 23,22 |
| taux en cosinus (10, 20 ou 40 époques) | 23,53 à 23,62 | neutre |
| moyenne mobile des poids (EMA 0,99 / 0,999) | 23,26 / 23,23 | 23,09 / 23,08 |
| décalage par fenêtre et par canal 0,1 / 0,2 / 0,4 | 23,44 / 23,24 / 23,23 | 23,06 / 22,92 / 22,92 |
| **cosinus + EMA 0,99 + décalage 0,2 (« recette »)** | **23,00** | **22,85** |
| recette avec réseau moyen / grand | 23,28 / 23,64 | plus le réseau est grand, plus il mémorise |
| recette + dropout 0,1 / + décroissance 0,01 | 23,74 / 23,19 | dropout nuisible, décroissance neutre |

**L'erreur vient surtout du format, pas du modèle.** Par tranche de RUL réelle (baseline → recette, 30 cycles) : 6-49 : 9,8 → 8,6 ; 50-99 : 23,5 → 22,0 ; 100-149 : 19,6 → 19,9 ; 150-195 : 41,0 → 40,6. Les moteurs encore sains (RUL ≥ 150, 15 % des fenêtres) pèsent environ la moitié de l'erreur quadratique et ne sont pas prévisibles. Deux modèles très différents (Gradient Boosting et CNN + GRU) butaient au même RMSE : la limite était l'information visible. Allonger l'historique (mêmes fenêtres évaluées, historique complété en répétant le premier cycle) :

| Historique visible (recette) | RMSE | Moyenne de 2 graines | Tranches 6-49 / 50-99 / 100-149 / 150-195 | s par époque |
|---|---|---|---|---|
| 30 cycles | 23,00 | 22,85 | 8,6 / 22,0 / 19,9 / 40,6 | 0,86 |
| 45 cycles | 20,97 | 20,80 | 6,6 / 19,7 / 18,6 / 37,4 | |
| 60 cycles | 20,14 | 19,95 | 6,3 / 18,6 / 18,1 / 36,0 | 1,1 |
| 90 cycles | 20,01 | 19,81 | 6,2 / 18,5 / 18,1 / 35,8 | 1,3 |
| **120 cycles (retenu)** | **19,82** | **19,44** | 6,7 / 18,3 / 18,2 / 35,0 | 1,55 |
| 150 cycles | 19,82 | 19,29 | 6,6 / 17,9 / 18,3 / 35,3 | 1,8 |

Un taux d'apprentissage de 0,001 est moins bon que 0,003 à 90 et 120 cycles (20,37 et 20,74) ; le réseau moyen n'apporte rien à 60 cycles (20,09). **Choix** (accord de l'utilisateur) : historique de 120 cycles (`cmapss/windows.py`, `CONTEXT`), réseau seulement ; la baseline et les vidéos gardent 30 cycles. `scripts/train.py --context N` (défaut 120) écrit ses résultats dans `train_results_h120.json` (30 : `train_results.json`), pour ne jamais mélanger deux historiques. La recette est un réglage nommé (`recette`) testé dès la génération 0, et l'EMA, le décalage et le cosinus font partie de l'espace de recherche.

Réserves : 2 plis et 2 graines par variante (écarts de 0,1 à 0,2 dans le bruit) ; sélection sur la validation, à confirmer par la validation croisée et le test. Sur le test, 266 moteurs sur 707 ont moins de 120 cycles connus et sont complétés.

### Débit mesuré sur GPU (RTX 2070 SUPER, 12 cœurs logiques)

Mesures du 2026-12-01 sur le pli 0 (112 708 fenêtres, lot 256, réglage par défaut, `cudnn.deterministic`), secondes par époque **d'entraînement seul**, en équivalent :

| Boucle | Entraînements en parallèle | s par époque |
|---|---|---|
| ordinaire (3 `.item()` par lot) | 1 × 12 threads | 2,07 à 2,64 |
| ordinaire | 4 × 3 threads | 1,40 à 1,58 |
| ordinaire | 6 × 2 threads | 1,59 |
| ordinaire | 12 × 1 thread | **plantage CUDA** (mémoire / erreur inconnue : trop de contextes sur 8 Go) |
| supprimer seulement les synchronisations | 1 | 2,00 (gain de 7 % : ce n'est pas le goulot) |
| **CUDA Graph + Adam fusionné** | **1 × 12 threads** | **0,72** |
| CUDA Graph + Adam fusionné | 2, 3 ou 4 | 0,84 à 0,85 (plus lent : les processus se partagent le GPU à tour de rôle, sans MPS sous Windows) |
| CUDA Graph + Adam fusionné, lot 128 / 512 | 1 | 0,95 / 0,62 |

Sur le pli 0 réel, avec validation à chaque époque, 8 époques : boucle ordinaire 3,55 s par époque, boucle accélérée 0,82 s par époque, **même trajectoire** (RMSE de validation 26,6 → 24,5 contre 26,3 → 24,4, même meilleure époque, même exactitude du régime ; réglage « combinée » : meilleure époque 8, RMSE 24,68 contre 24,81). Estimation GPU utilisée par `--dry-run` : 0,72 s par époque.

Points d'attention (appris pendant la mise au point) : le graphe lit les adresses mémoire de `X`, `y`, `reg` et du modèle, qui doivent rester vivants (sinon la mémoire est réutilisée et l'entraînement diverge en `nan` sans erreur) ; les gradients sont des tampons statiques (jamais de `zero_grad(set_to_none=True)` après la capture) ; l'échauffement de la capture ne fait pas bouger les poids et les statistiques de BatchNorm sont remises à leur état d'avant.

**Estimation de la durée** (simulation `--dry-run`, d'après ce débit et **20 époques supposées** par entraînement ; le vrai nombre d'époques n'est connu qu'après les premiers entraînements, et les gros réseaux ou les petits lots sont plus lents) : recherche par défaut (66 réglages) ≈ 5 h pour la phase 1 (132 entraînements) plus ≈ 1 h pour la phase 2 (27), validation croisée ≈ 1 h (20 de plus), final < 1 h. Au total une demi-journée de calcul. Réduire avec `--search-n` (par exemple 20) ou `--top` ; augmenter avec `--search-n 150` si besoin. L'estimation sera corrigée par le script lui-même (reste estimé après chaque entraînement terminé).

### Essais courts déjà faits (avec l'accord de l'utilisateur pour le dernier)

Tous sur le pli 0, λ = 0,05, graine 0 (et 1 à 3 pour le premier), 17 capteurs, plafond 150, sans réglage particulier. La baseline donne **23,94** sur ce pli (24,10 en moyenne sur les 5 plis).

| Essai | RMSE de validation |
|---|---|
| 4 graines, 3 époques chacune | 24,3 à 24,9 (le réseau apprenait encore) |
| **1 graine, 12 époques** (arrêt précoce à l'époque 11, patience 8) | meilleur **24,46 à l'époque 3**, puis 24,9 · 26,2 · 26,3 · 26,8 · 27,7 · 28,2 · 28,1 · **29,1** |

**Constat : le réseau surapprend dès l'époque 3.** L'erreur d'entraînement continue de baisser (MSE normalisée 0,028 → 0,006) pendant que l'erreur de validation remonte (0,0191 → 0,0307). À son meilleur moment (époque 3), il **ne bat pas la baseline** (24,46 contre 23,94 sur ce pli). C'est une seule graine sur un seul pli : une indication forte, pas une preuve. Le journal complet de cet essai est `viz/entrainement/journal.jsonl` ; la vidéo d'essai `reports/videos/entrainement_essai_simple.mp4` le montre honnêtement (ses légendes sont choisies d'après les valeurs du journal : elles disent que l'erreur remonte et que le réseau ne bat pas encore la baseline).

**Conséquence : la recherche d'hyperparamètres (étape R) vient avant tout le reste.** Lancer la validation croisée avec le réseau de l'essai mesurerait un réseau qui, au mieux, égale la baseline. Les régularisations (dropout, bruit sur les entrées, décroissance des poids, réseau plus petit, leur combinaison) et d'autres paramètres (taille, noyau, taux d'apprentissage, lots, λ, plafond) sont donc comparés pli par pli à « aucune ». Le réglage « aucune » est exactement le réseau de cet essai : sa courbe sert de référence.

## Résultats de l'entraînement complet (2026-12-01, historique de 120 cycles)

Lancé avec l'accord de l'utilisateur : `scripts/train.py --search --cv --final --live --device cuda --generations 12 --population 12 --top 6 --epochs 20 --patience 8`. La recherche est évolutive (`cmapss/evolution.py`) et remplace la recherche aléatoire décrite dans « Protocole ». Terminé sans erreur : **295 entraînements** (265 de recherche, 25 de validation croisée, 5 finaux), environ 1 h 30 de calcul sur la RTX 2070 SUPER. Résultats complets dans `data/processed/train_results_h120.json` (non versionné).

### Réglage retenu (`g09-09`)

Réseau **petit** (16/32 canaux, 32 unités, **10 706 paramètres**), noyau 5, taux d'apprentissage 0,003 en cosinus, lot 128, décroissance des poids 0,001, décalage par fenêtre 0,4, EMA 0,999, λ = 0,05, plafond de RUL **175**, sans dropout ni bruit gaussien.

### Validation croisée (5 plis × 5 graines)

| | RMSE de validation |
|---|---|
| Baseline Gradient Boosting (mêmes plis) | 24,10 |
| Réseau « aucune » (recherche, 5 plis, 1 graine) | 23,00 |
| **`g09-09`** | **20,35** (écart entre plis 1,03 ; entre graines 0,32) |

Meilleure époque médiane : 3. Exactitude du régime : 71,9 %.

### Test (707 moteurs, une fenêtre par moteur)

> **Attention (2026-12-02)** : une erreur a été trouvée ensuite. Les modèles finaux ci-dessous ont été entraînés avec un taux en cosinus étalé sur 3 époques au lieu de 20 : ils ne suivent pas le protocole validé. Voir `journal.md`, entrée 38.

Modèles finaux entraînés sur tout l'entraînement (3 époques, 5 graines).

| Jeu | RMSE baseline | RMSE réseau (ensemble) | RMSE réseau (moyenne des 5 modèles) | Score PHM08 baseline | Score PHM08 réseau (ensemble) | Biais baseline | Biais réseau (ensemble) |
|---|---|---|---|---|---|---|---|
| FD001 | **15,91** | 17,50 | 18,11 | **590** | 894 | +5,0 | +4,4 |
| FD002 | 23,67 | **19,86** | 20,50 | 4 307 | **3 444** | −3,3 | +1,4 |
| FD003 | **16,61** | 18,78 | 19,28 | **610** | 1 593 | +6,7 | +7,5 |
| FD004 | 23,23 | **19,56** | 20,10 | 3 389 | **2 886** | −2,0 | +0,7 |
| **Total** | 21,67 | **19,29** | 19,87 (écart-type 0,40) | 8 897 | **8 816** | −0,3 | +2,5 |

- **Au total, le réseau bat la baseline en RMSE** (19,29 contre 21,67, soit 11 % de moins). Chaque modèle seul la bat aussi (19,19 à 20,24 selon la graine).
- **Il gagne sur les jeux à 6 conditions (FD002, FD004) et perd sur les jeux à une condition (FD001, FD003).**
- **Score PHM08 : pas de gain net** (8 816 contre 8 897 au total). Sur FD001 et FD003, il est nettement moins bon que celui de la baseline.
- Prédictions tardives : 57 % contre 54 % pour la baseline ; biais le plus fort sur FD003 (+7,5 cycles).
- **Régime de panne (test, ensemble)** : FD001 100 %, FD002 99,6 %, FD003 46 %, FD004 48 %, total 74 % (baseline sur FD003 et FD004 : 49 % et 54 %). Sur les jeux à deux modes, moins d'un moteur sur deux est classé « deux modes ». L'étiquette proxy, donnée par jeu et non par moteur, reste le point faible.

### Réserves et pistes (non vérifiées)

- La validation croisée est légèrement optimiste (arrêt précoce et choix du réglage sur la validation). Le test n'a servi qu'à l'évaluation finale.
- Le RMSE de validation et celui du test ne se comparent pas directement (ensembles de fenêtres différents).
- Le plafond de 175, choisi par la recherche sur le RMSE de validation, est **peut-être** une cause de l'optimisme sur le test : à mesurer avant de conclure. Autres pistes : choisir le réglage sur un critère qui pénalise les retards, ou combiner réseau et baseline.
- La campagne mesurait 19,82 pour la recette à 120 cycles sur les plis 0 et 1 ; la validation croisée du meilleur réglage donne 20,35 sur les 5 plis : les deux chiffres ne portent pas sur les mêmes plis.

## Journal d'entraînement (`viz/entrainement/journal.jsonl`)

Écrit ligne par ligne par `cmapss/train.py` (format commun, `cmapss/journal.py`) :

| Événement | Contenu |
|---|---|
| `meta` | architecture et paramètres par couche, configuration, graine, périphérique, threads, **scores de la baseline** (lus dans `baseline_results.json`, jamais saisis à la main) |
| `probe` | moteur de démonstration de la validation (premier moteur FD001) et vraies RUL |
| `layers` | par couche : norme des poids, activations moyennes, part de canaux « éteints », **noyaux de la convolution 1** ; à l'époque 0 (départ) puis à chaque époque |
| `prediction` | prédictions du réseau sur le moteur de démonstration, à l'époque 0 puis à chaque époque |
| `batch` | perte moyenne tous les 50 lots |
| `epoch` | pertes d'entraînement et de validation, RMSE, score PHM08, biais, taux de retard, exactitude du régime, durée |
| `best`, `early_stop`, `final`, `check`, `end` | meilleure époque, arrêt, bilan, contrôle du modèle restauré, fin |

## Interface (`viz/entrainement/`)

- **`live.html`** : tableau de bord d'un seul écran, **mis à jour en direct** (relit le journal chaque seconde, ignore une dernière ligne en cours d'écriture) : état et durée, 4 chiffres clés (RMSE contre baseline, score, régime, durée d'une époque), schéma du réseau avec poids mesurés par couche et poids de la convolution 1, pertes, erreur de validation, prédictions sur un moteur de démonstration. Marche aussi sur un journal terminé. Lancer `python scripts/serve_viz.py --path entrainement/live.html`. Le bouton « Enregistrer » filme l'onglet (Chrome ou Edge ; Échap pour arrêter ; **non testé**, action humaine).
- **`index.html`** : vidéo grand public en 4 scènes (le réseau ; il apprend ; ses prédictions se précisent ; il s'arrête au bon moment et la comparaison à la baseline), une phrase par scène, rejouée depuis le journal avec `viz/lib/core.js`. `python scripts/record_viz.py --page entrainement/index.html` produit `reports/videos/entrainement_simple.mp4`.

**Vérifié** sur de vrais journaux : `live.html` pendant l'entraînement (captures à plusieurs instants, sans erreur console), `index.html` sur le journal complet de l'essai de 12 époques (captures regardées, légendes et chevauchements corrigés, vidéo d'essai rendue). Journal : `seq` contigu, événement `end`, contrôle du modèle restauré vrai.

## Limites

- **λ** est comparé avec une seule graine : si les écarts pli par pli sont sous le bruit, on le dira plutôt que de conclure.
- L'arrêt précoce utilise la validation : l'estimation de validation croisée est légèrement optimiste ; le test, lui, ne sert qu'à l'évaluation finale.
- Étiquette de régime : un proxy par jeu ; la baseline reconnaît mal FD003 et FD004 (49 % et 54 %), le réseau peut ne pas mieux faire.
- La structure du réseau ne change pas pendant l'entraînement : « l'évolution de l'architecture » montrée est celle des poids et des activations.
- CUDA testé sur le PC de l'utilisateur (RTX 2070 SUPER, 8 Go, pilote 621.47, PyTorch 2.15.0+cu134, `scripts/check_gpu.py`). Les nombres GPU et CPU ne sont pas identiques.
