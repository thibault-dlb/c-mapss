# C-MAPSS : maintenance prédictive

Projet étudiant : entraîner un modèle d'IA pour la **maintenance prédictive** (prédiction de la durée de vie restante, RUL) sur le jeu de données NASA C-MAPSS.

**Rapport non technique (en anglais, PDF de 14 pages) : [reports/C-MAPSS_report.pdf](reports/C-MAPSS_report.pdf).** Résultat actuel : **15,95 cycles de RMSE sur le test** (baseline : 21,67), obtenu le 2026-12-03 ([docs/amelioration2.md](docs/amelioration2.md)). Depuis le 2026-12-05, un **second modèle « fin de vie »** pour les derniers vols ([docs/amelioration3.md](docs/amelioration3.md)).

## Objectif du projet

### Problème posé

Pour un moteur d'avion (turbofan) en service, on dispose de mesures de capteurs enregistrées à chaque cycle (un vol). L'objectif est de **prédire combien de cycles il reste avant la panne** : c'est la RUL (*Remaining Useful Life*, durée de vie utile restante). Une bonne prédiction permet de planifier la maintenance avant la panne, sans retirer un moteur trop tôt ni trop tard.

### Ce que le modèle doit faire

- **Entrées :** l'historique récent d'un moteur (**120 cycles** visibles par le réseau depuis le 2026-12-01, au lieu de 30 : voir plus bas), avec pour chaque cycle les **capteurs utiles** et les **3 réglages opérationnels (conditions de vol)**.
  Depuis le 2026-12-03, le modèle final reçoit aussi l'**âge du moteur** (nombre de cycles déjà faits) et certains de ses modèles lisent tout l'historique depuis le premier cycle.
- **Sortie principale :** la RUL du moteur au dernier cycle observé.
- **Sortie secondaire :** le régime de panne probable, pour que le modèle **devine lui-même le mode de panne** au moment du test, sans qu'on le lui indique.

### Données utilisées

**Les quatre sous-ensembles FD001 à FD004 sont utilisés ensemble** pour l'entraînement, soit 160 359 lignes et 709 moteurs.

| Jeu | Conditions de vol | Modes de panne |
|---|---|---|
| FD001 | 1 | 1 (HPC) |
| FD002 | 6 | 1 (HPC) |
| FD003 | 1 | 2 (HPC et fan) |
| FD004 | 6 | 2 (HPC et fan) |

Le modèle ne reçoit **pas** l'identifiant du jeu en entrée : il doit s'adapter seul aux conditions de vol et au mode de panne.

### Choix de conception arrêtés

| Sujet | Choix |
|---|---|
| Normalisation des capteurs | Par condition de vol |
| Plafond de RUL à l'entraînement | Choisi sur la validation : 150 pour la baseline, 175 pour le meilleur réseau |
| Fenêtres plus courtes que 30 cycles | Complétées en répétant le premier cycle |
| Historique visible par le réseau | **120 cycles** (décidé le 2026-12-01 après mesure : RMSE de validation 23,0 avec 30 cycles, 19,8 avec 120). Les fenêtres évaluées restent les mêmes (elles se terminent à partir du 30e cycle) ; l'historique manquant est complété en répétant le premier cycle. La baseline garde 30 cycles. |
| Mode de panne | Apprentissage multitâche : une tête RUL et une tête de classification avec étiquette proxy |
| Validation | Validation croisée à 5 plis, découpage par moteur (jamais par ligne) |
| Code | Scripts Python, pas de notebook |
| Matériel | Mise au point sur CPU, entraînement sur un PC avec GPU CUDA (RTX 2070 SUPER) |

### Architecture

1. **Baseline (faite) :** Gradient Boosting sur des statistiques calculées sur la fenêtre, plus les conditions de vol. Elle sert de point de comparaison.
2. **Réseau :** un petit CNN 1D suivi d'un GRU, avec une tête RUL et une tête de classification du régime de panne.
3. **Modèle final (2026-12-02) :** la moyenne de ce réseau et d'un Gradient Boosting enrichi.

### Évaluation

- Chaque sous-ensemble est évalué **séparément** sur son propre jeu de test, avec les vraies RUL des fichiers `RUL_FD00x.txt`.
- Deux métriques : le **RMSE** et la **score function asymétrique de PHM08** (les prédictions tardives sont plus pénalisées que les précoces).
- Comme chaque test ne donne qu'une prédiction par moteur (100 pour FD001), le score est bruité : il sera complété par la validation croisée et par plusieurs entraînements avec des graines différentes.

### Livrables prévus

- Des scripts reproductibles (préparation des données, entraînement, évaluation).
- Les résultats chiffrés par jeu et des figures (prédiction contre RUL réelle).
- Cette documentation (`docs/`), qui sert de base au rapport.

### Limites à garder en tête

- Les données sont **synthétiques** (simulateur) : un bon score ici ne garantit pas les mêmes performances sur de vrais moteurs.
- Les fichiers ne donnent le mode de panne que **par jeu**, pas par moteur. La classification du régime est donc un proxy grossier (« HPC seul » contre « deux modes possibles »), pas un diagnostic exact.
- Il y a peu de moteurs indépendants (100 à 260 par jeu) : il faut un modèle de taille modeste et une validation par moteur pour éviter une évaluation trop optimiste.

## Contenu du dépôt

| Chemin | Description |
|---|---|
| `data/CMAPSSData.zip` | Archive d'origine téléchargée depuis la NASA |
| `data/raw/` | Fichiers extraits (`train_*`, `test_*`, `RUL_*`, `readme.txt`, article PDF) |
| `docs/datasets.md` | Les deux pages NASA analysées |
| `docs/donnees.md` | Format, statistiques et suffisance des données |
| `docs/article-saxena-2008.md` | Résumé de l'article de référence (PHM08) |
| `docs/exploration.md` | Résultats de l'exploration des données |
| `scripts/explore.py` | Script d'exploration (figures dans `reports/figures/`) |
| `docs/normalisation.md` | Normalisation par condition de vol, journal d'événements, page et vidéos |
| `cmapss/` | Code commun : chargement (`data.py`), normalisation (`normalisation.py`), plis (`folds.py`), journal (`journal.py`) |
| `scripts/normalise.py` | Plis, scalers par pli, contrôles ; `--journal` écrit le journal de la page |
| `scripts/serve_viz.py`, `scripts/record_viz.py` | Servir la page de visualisation ; produire la vidéo (MP4) |
| `viz/normalisation/` | Page D3 qui rejoue `journal.jsonl` (version simple et version `?mode=tech`) |
| `docs/fenetres.md` | Fenêtres glissantes : règles, effectifs réels, vidéo |
| `cmapss/windows.py`, `scripts/fenetres.py` | Fabrication des fenêtres de 30 cycles ; contrôles et journal de la vidéo |
| `viz/fenetres/`, `viz/lib/` | Page de la vidéo des fenêtres ; cœur commun des pages (`core.js`, style, D3) |
| `docs/baseline.md` | Chargeur par pli, métriques (RMSE, score PHM08), baseline Gradient Boosting, résultats chiffrés |
| `cmapss/loader.py`, `metrics.py`, `baseline.py`, `scripts/baseline.py` | Chargeur par pli ; métriques ; statistiques de fenêtre et modèle ; validation croisée, test, journaux |
| `viz/metriques/`, `viz/baseline/` | Pages des vidéos des métriques et de la baseline |
| `docs/reseau.md` | Réseau CNN 1D + GRU, perte, protocole (5 plis × 5 graines), journal et interface d'entraînement, débit mesuré |
| `cmapss/model.py`, `cmapss/train.py`, `scripts/train.py` | Réseau ; perte, boucle d'entraînement, arrêt précoce, journal ; étapes A, B, C |
| `viz/entrainement/`, `viz/lib/record.js` | Tableau de bord d'entraînement en direct (`live.html`) et vidéo grand public (`index.html`) |
| `viz/evolution/` | Vidéo simple « ce qui évolue pendant l'entraînement » (forme fixe, filtres, prédictions, erreur), rejouée depuis une copie du journal réel de l'essai |
| `cmapss/search.py` | Espace de recherche d'hyperparamètres, tirage reproductible, classement pli par pli |
| `docs/amelioration.md`, `scripts/campaign.py` | Campagne d'amélioration : protocole, pistes essayées, résultats ; banc d'essai |
| `docs/amelioration2.md`, `scripts/campaign2.py`, `search2.py`, `select2.py` | Deuxième campagne : protocole, résultats ; banc d'essai, recherche de réglages, choix du mélange, lecture du test |
| `docs/amelioration3.md`, `cmapss/gravite.py`, `scripts/campaign3.py`, `cmapss/arbitre.py` | Troisième campagne : note « de gravité » (plus la panne est proche, plus l'erreur compte), entraînement avec cette note, recalage, règle et résultats ; arbitre essayé et écarté |
| `docs/campagne3_*.json` | Mélange de fin de vie figé avant confirmation, réglages, résultat du test, chiffres du rapport |
| `cmapss/traj.py`, `wnet.py`, `seqnet.py`, `tab.py`, `similarity.py`, `ensemble.py`, `memory.py` | Trajectoires à plat et mesure de validation ; réseau à fenêtres ; modèles sur toute la vie ; modèles sur résumés ; pistes écartées ; surveillance de la mémoire |
| `docs/campagne2_*.json` | Réglages du modèle final, liste fermée écrite avant le test, résultat du test |
| `scripts/dashboard.py`, `tableau2.py`, `viz/dashboard/` | Tableau de bord (anglais) : résultat de la deuxième campagne, figé dans `docs/campagne2_tableau.json` |
| `scripts/graphe_erreur.py`, `reports/figures/erreur_selon_vols_restants.png` | Erreur moyenne selon les vols restants |
| `reports/C-MAPSS_report.pdf` | **Rapport non technique en anglais** (14 pages) ; source `reports/report/report.html`, figures et PDF refaits par `scripts/report_pdf.py` (impression avec Microsoft Edge) |
| `tests/` | Tests `pytest` (ceux du GPU sont ignorés sans CUDA) |
| `docs/plan.md` | Plan du projet et décisions en suspens |
| `docs/journal.md` | Journal chronologique des actions réalisées |

## État actuel

- Données téléchargées et extraites.
- Analyse documentaire terminée (pages NASA, article, statistiques).
- Exploration des données faite (`docs/exploration.md`).
- Normalisation par condition de vol faite et testée, avec sa visualisation filmable (`docs/normalisation.md`).
- Fenêtres glissantes faites et testées, avec leur vidéo (`docs/fenetres.md`).
- Chargeur par pli, métriques et baseline faits, avec leurs deux vidéos (`docs/baseline.md`) : score à battre RMSE 21,67 sur le test, plafond de RUL 150.
- **Réseau entraîné le 2026-12-01** (recherche évolutive, validation croisée, 5 modèles finaux ; détail dans `docs/reseau.md`). Tout nouvel entraînement ne se lance qu'avec l'accord de l'utilisateur.

- **Campagne d'amélioration du 2026-12-02** (`docs/amelioration.md`) : le modèle final, moyenne du réseau (avec l'écart de chaque capteur au début de vie) et d'un Gradient Boosting qui regarde plusieurs longueurs d'historique, **bat la référence sur les quatre jeux**.

  | RMSE sur le test (cycles) | FD001 | FD002 | FD003 | FD004 | Total | Score PHM08 |
  |---|---|---|---|---|---|---|
  | Baseline d'origine | 15,9 | 23,7 | 16,6 | 23,2 | 21,7 | 8 897 |
  | Réseau du 2026-12-01, erreur de taux corrigée | 17,2 | 19,7 | 18,3 | 19,4 | 19,1 | 8 463 |
  | **Modèle final** | **14,3** | **19,1** | **15,9** | **18,6** | **17,9** | **5 998** |

  Le mode de panne reste mal reconnu sur FD003 et FD004.
- **Deuxième campagne, 2026-12-02 au soir à 2026-12-03 matin** (`docs/amelioration2.md`) : le nouveau modèle final est la moyenne pondérée de **8 modèles** de quatre familles (réseaux sur les 120 derniers cycles, réseaux sur toute la vie, perceptrons et XGBoost sur des résumés), qui reçoivent tous l'âge du moteur. Choisi en validation, confirmé sur deux découpages jamais utilisés (16,85 et 16,86 contre 19,00 et 19,17), puis lu une seule fois sur le test :

  | RMSE sur le test (cycles) | FD001 | FD002 | FD003 | FD004 | Total | Score PHM08 |
  |---|---|---|---|---|---|---|
  | Modèle final du 2026-12-02 | 14,3 | 19,1 | 15,9 | 18,6 | 17,9 | 5 998 |
  | **Modèle final du 2026-12-03** | **13,9** | **17,6** | **13,4** | **15,9** | **15,95** | **4 852** |

  Écart absolu moyen : 10,2 cycles (médian : 5,0). Le mode de panne n'a pas été retravaillé. Réserves : troisième lecture du test ; l'âge suppose que l'historique commence au premier vol.
- **Troisième campagne, 2026-12-03 au 2026-12-05** (`docs/amelioration3.md`) : nouvelle note où l'erreur compte d'autant plus que la panne est proche (trop annoncer comptant double ; plus petit = meilleur). Un mélange de **9 modèles** entraînés avec cette note, puis recalé, a été figé, confirmé sur deux découpages jamais utilisés et lu une seule fois sur le test. La règle d'adoption (au moins 10 % de mieux, partout) est remplie : **deux modèles, un par usage**.

  | Note de fin de vie | validation B | validation C | test | RMSE au test |
  |---|---|---|---|---|
  | Modèle officiel (8 modèles) | 12,2 | 12,6 | 8,9 | **15,95** |
  | Modèle officiel, annonces recalées | 8,9 | 9,2 | 8,4 | 18,5 |
  | **Modèle de fin de vie** | **6,0** | **6,0** | **5,1** | 18,7 |

  En validation, intervenir dès que 8 vols sont annoncés rate 0,4 % des cas à 5 vols ou moins (officiel : 16 %, recalé : 3,5 %). Au test (aucun moteur à moins de 6 vols), la différence avec l'officiel recalé aux seuils d'intervention n'est que d'un moteur sur 71. Réserves : note choisie par nous, quatrième lecture du test.
- Exigence : normalisation et entraînement doivent être visuels et filmables (voir `docs/plan.md`). Fait pour la normalisation, les fenêtres, les métriques, la baseline et l'entraînement (tableau de bord en direct utilisé pendant l'entraînement complet ; vidéo finale à faire).
- Environnement Python configuré (`.venv`, voir `requirements.txt` et `docs/plan.md`).

## Commandes utiles

```powershell
.\.venv\Scripts\python.exe -m pytest                                  # tests
.\.venv\Scripts\python.exe scripts\normalise.py --journal            # plis, scalers, journal de la page
.\.venv\Scripts\python.exe scripts\fenetres.py --journal              # fenêtres sur les données réelles + journal de la vidéo
.\.venv\Scripts\python.exe scripts\serve_viz.py                      # pages de visualisation (localhost:8765/normalisation/ ou /fenetres/)
.\.venv\Scripts\python.exe -m playwright install chromium             # une fois, pour la vidéo automatique
.\.venv\Scripts\python.exe scripts\record_viz.py                     # vidéo de la normalisation (reports\videos\)
.\.venv\Scripts\python.exe scripts\record_viz.py --page fenetres/index.html   # vidéo des fenêtres
.\.venv\Scripts\python.exe scripts\baseline.py --all                 # validation croisée (plusieurs minutes), test, journaux
.\.venv\Scripts\python.exe scripts\record_viz.py --page metriques/index.html   # vidéo des métriques (puis baseline/index.html)
.\.venv\Scripts\python.exe scripts\serve_viz.py --path entrainement/live.html   # tableau de bord d'entraînement en direct
.\.venv\Scripts\python.exe scripts\dashboard.py                                  # tableau de bord des essais (anglais), localhost:8765/dashboard/
.\.venv\Scripts\python.exe scripts\record_viz.py --page evolution/index.html     # vidéo « ce qui évolue » (journal réel de l'essai, 64 s)
# Entraînement (à ne lancer qu'avec l'accord de l'utilisateur) : scripts\train.py --search --dry-run (plan sans rien lancer) | --search | --cv | --final | --smoke (voir docs/reseau.md)
```

## Installation

Il y a deux fichiers selon la machine (PyTorch ne s'installe pas de la même façon avec ou sans GPU NVIDIA) :

| Machine | Fichier |
|---|---|
| Sans GPU NVIDIA (CPU) | `requirements-cpu.txt` |
| Avec GPU NVIDIA (CUDA) | `requirements-cuda.txt` |

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt    # ou requirements-cuda.txt
.\.venv\Scripts\python.exe scripts\check_gpu.py                      # vérifie torch et le GPU
```

`requirements-cuda.txt` vise CUDA 13.4 (`cu134`). Si `nvidia-smi` indique une version CUDA plus ancienne que 13.4 en haut à droite, remplacer `cu134` par `cu132` dans ce fichier. `requirements.txt` seul contient les bibliothèques communes, sans PyTorch.

Les scripts devront choisir le périphérique avec `"cuda" if torch.cuda.is_available() else "cpu"`.

## Source

- Page NASA : <https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data>
- Téléchargement direct : <https://data.nasa.gov/docs/legacy/CMAPSSData.zip>
- Licence : non spécifiée sur la page NASA.
