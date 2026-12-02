# Campagne d'amélioration du réseau (à partir du 2026-12-02)

Accord de l'utilisateur : « test tout, débrouille toi […] lance autant d'entraînement que tu veux », avec des commits et des push réguliers.

## Point de départ

Entraînement complet du 2026-12-01 (`reseau.md`) : le réseau (réglage `g09-09`, historique de 120 cycles) bat la baseline au total sur le test mais perd sur FD001 et FD003, alors qu'il la bat sur les quatre jeux en validation.

Constats faits le 2026-12-02 en relisant les résultats, **y compris ceux du test** (diagnostic, pas sélection) :

- au test, l'optimisme se concentre sur les moteurs dont on connaît moins de 120 cycles. À RUL réelle égale (50 à 100), biais de +23,5 cycles avec un historique court contre −0,5 avec un historique complet ;
- hypothèse : la longueur du palier de remplissage (premier cycle répété) révèle l'âge du moteur, et le réseau en déduit « moteur jeune, loin de la panne » ;
- **erreur trouvée** : l'entraînement final étalait le taux en cosinus sur 3 époques au lieu de 20 (corrigé ; voir `journal.md`, entrée 38). Le test publié (19,29) ne correspond pas au protocole validé.

## Protocole (fixé avant les essais)

- **Validation « façon test »** : le test donne une prédiction par moteur, à un moment au hasard. En validation, chaque moteur pèse donc autant (`cmapss/metrics.py`, `evaluate_engines`), au lieu de peser selon son nombre de fenêtres. Mêmes fenêtres, mêmes plis qu'avant.
- **Critère principal** : RMSE « façon test » de validation, moyen sur les 5 plis ; l'arrêt précoce utilise la même mesure (`stop_on="rmse_moteur"`). Suivis aussi : RMSE par fenêtre, biais, score PHM08 attendu, détail historique court (moins de 120 cycles) et long.
- **Tri** : 5 plis, 1 graine, comparaison pli par pli à la référence `ref` (= `g09-09`). Une piste est **candidate** si elle gagne en moyenne et sur au moins 4 plis sur 5.
- **Confirmation** : les candidates sont refaites avec plusieurs graines ; les combinaisons sont mesurées de la même façon.
- **Le test n'est évalué qu'une fois, à la toute fin** : la configuration finale choisie sur la validation, et l'ancienne référence avec l'erreur corrigée.
- Réserve à garder : le diagnostic de départ a regardé le test ; le prochain score de test sera donc un peu moins neutre qu'un premier essai.

Outil : `scripts/campaign.py` (`run`, `report`, `list`) ; prédictions de validation dans `data/processed/campaign/` (non versionné).

## Leviers ajoutés (désactivés par défaut)

| Paramètre | Effet |
|---|---|
| `hist_crop` | avec cette probabilité, raccourcit au hasard l'historique d'une fenêtre à l'entraînement |
| `engine_alpha` | poids de chaque fenêtre ∝ (nombre de fenêtres du moteur)^−α |
| `late_weight` | les prédictions tardives coûtent plus cher |
| `huber` | perte de Huber |
| `arch` | `gru` (référence), `attn`, `mean`, `lstm`, `gru2`, `tcn`, `cnn`, `transformer` |
| entrées `delta` | écart de chaque capteur à la moyenne des 20 premiers cycles connus du moteur |

## Résultats

### 1. Vérification du diagnostic (2026-12-02, validation seulement, `ref` sur 2 graines)

| Validation « façon test », 5 plis | RMSE | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|---|
| `ref` (réseau g09-09) | 20,50 | 19,49 | 20,19 | 19,05 | 21,63 |
| baseline (plafond 150) | 24,04 | 21,61 | 24,92 | 21,66 | 24,88 |
| baseline avec poids par moteur | 24,05 | 21,70 | 24,76 | 21,75 | 25,01 |
| moyenne `ref` + baseline | 20,29 (gagne sur 4 plis sur 5) | 18,67 | 20,34 | 18,54 | 21,42 |

**Donner le même poids à chaque moteur ne reproduit pas le renversement du test** : le réseau reste meilleur sur les quatre jeux, et il n'y est pas optimiste sur les historiques courts (biais −0,9 contre environ +18 au test sur FD001 et FD003).

Même mesure restreinte à des tranches de RUL réelle :

| FD001 et FD003 | RMSE réseau (biais) | RMSE baseline (biais) |
|---|---|---|
| RUL 6 à 195 (validation actuelle) | 19,35 (+2,0) | 21,64 (−0,5) |
| **RUL 6 à 145 (plage réelle de leur test)** | **17,26 (+4,6)** | **17,31 (+4,7)** |
| RUL 6 à 145, historique court | 22,34 (+9,8) | 20,98 (+6,7) |
| RUL 146 à 195 | 24,15 (−13,6) | 34,36 (−30,1) |

**Conclusion** : sur FD001 et FD003, tout l'avantage du réseau en validation vient des moteurs encore très sains (RUL 146 à 195), qui **n'existent pas dans leur test** (maximum 145 ; 194 et 195 pour FD002 et FD004). Entre 6 et 145, les deux modèles sont à égalité. L'hypothèse de la fuite par le remplissage n'explique au plus qu'une petite part (historiques courts). Le reste de l'écart au test (environ 2 cycles sur 100 moteurs par jeu) est de l'ordre du bruit d'échantillonnage, et l'erreur de taux de l'entraînement final peut aussi y contribuer.

La plage de validation 6 à 195 vient elle-même du test pris dans son ensemble. La resserrer jeu par jeu utiliserait davantage le test : ce choix sera posé à l'utilisateur, chiffres à l'appui. Le tri des pistes ne dépend pas de ce choix (les prédictions sont enregistrées).

### 2. Question de l'utilisateur : et si le réseau savait de quelle flotte vient le moteur ?

Essai ponctuel (script hors dépôt), réglage `ref`, 5 plis, 1 graine, validation seulement. La flotte est donnée en 4 entrées supplémentaires.

| Validation « façon test » (RMSE) | sans la flotte | avec, valeurs 0 / 5 | avec, valeurs 0 / 1 jamais brouillées |
|---|---|---|---|
| Total | 20,40 | 21,59 (0 pli gagné sur 5) | 21,84 (0 sur 5) |
| FD001 / FD002 | 19,23 / 20,09 | 19,74 / 21,82 | 19,70 / 21,88 |
| FD003 / FD004 | 19,18 / 21,51 | 19,98 / 22,48 | 20,68 / 22,88 |
| FD001 et FD003, RUL 6 à 145 | 17,24 | 17,70 | 18,02 |
| FD001 et FD003 : part des prédictions au-dessus de 145 | 18 % | 17 % | 17 % |

- **La flotte n'aide pas, elle dégrade** (les deux codages, aucun pli gagné). Cause non établie.
- **Elle n'apprend pas la limite de 145** : à l'entraînement, FD001 et FD003 montent à 361 et 524 cycles restants (FD002 377, FD004 542). La limite n'existe que dans leur test.
- La tête « mode de panne » n'aurait plus de sens : la flotte donne directement l'étiquette.
- Correction d'une affirmation précédente : une limite par flotte ne demande pas que le réseau connaisse la flotte. On peut l'appliquer après coup aux prédictions (le fichier de test dit la flotte) ; cela reste une règle tirée des réponses du test.

La décision initiale (pas de flotte en entrée) est conservée.

### 3. Tri (2026-12-02, plis 0 et 1, graine 0)

Objectif de l'utilisateur : finir vers 11 h 30. Le tri complet a donc été arrêté après 2 plis ; seules les pistes proches ou meilleures sont poursuivies sur les 5 plis. RMSE « façon test » (critère A), référence `ref` = 19,36.

| Effet | Variantes (RMSE sur les plis 0 et 1) |
|---|---|
| **Décalage aléatoire par fenêtre : levier le plus fort** | sans : 23,06 · 0,2 : 20,68 · 0,4 (`ref`) : 19,36 · **0,8 : 19,10** |
| Meilleures que `ref` (poursuivies) | `cap150` 19,23 · `retard2` 19,23 · `bruit01` 19,26 · `gru2` 19,26 · `poids1` 19,28 |
| Proches, sans gain | `poids05` 19,40 · `noyau9` 19,42 · `crop50` 19,43 · `poids15` 19,48 · `grand` 19,52 |
| Moins bonnes | `mean` 19,61 · `attn` 19,63 · `noyau3` 19,67 · `retard15` 19,68 · `huber03` 19,70 · `crop25` 19,71 · `crop100` 19,73 · `moyen` 19,73 · `tcn` 19,76 · `lam0` 19,80 · `lam02` 19,84 · `lstm` 20,01 · `huber01` 20,22 |
| Nettement moins bonnes | `cap135` 20,59 · `cap200` 21,08 · `cnn` 21,03 · `dropout02` 22,02 · `transformer` 22,41 · `cap125` 22,55 |
| Méthode de référence enrichie | baseline 23,43 · stats sur 30 et 120 cycles 21,56 · sur 10, 30, 60, 120 : 20,45 · idem, 600 itérations : 20,25 |

- Raccourcir l'historique au hasard n'apporte rien : cohérent avec la section 1.
- Aucune autre architecture ne fait nettement mieux que le petit CNN + GRU.
- La méthode de référence gagne environ 3 cycles en regardant plusieurs longueurs d'historique : une grande partie de l'avance du réseau venait de l'historique long.

### 4. Confirmations, référence enrichie et mélanges (2026-12-02, 9 h 25 à 9 h 45)

Sur les 5 plis (graine 0), critères A et B :

| Modèle | A | B | plis gagnés contre `ref` (A) |
|---|---|---|---|
| `ref` | 20,40 | 19,55 | |
| `decalage08` | 20,10 | 19,27 | 4/5 |
| `gb_multi_delta` (référence enrichie : 4 longueurs d'historique et écarts au début de vie) | 20,34 | 19,26 | 3/5 |
| `ref` + `gb_multi_delta` (moyenne) | 19,20 | 18,32 | 5/5 |
| **`decalage08` + `gb_multi_delta`** | **19,17** | **18,30** | **5/5** |

- Les autres petits gains du tri ne tiennent pas sur 5 plis : `cap150` −0,07 (3/5), `retard2` −0,03 (2/5), `bruit01` −0,01, `gru2` +0,02, `poids1` +0,26.
- Optimisation (plis 0 et 1) : aucun réglage de taux, de lot, d'EMA ou de décroissance ne fait mieux, hormis `ema099` (−0,06, dans le bruit). 120 cycles d'historique reste le meilleur (30 : 23,12 ; 60, 90 et 150 : environ 20,25 contre 19,36).
- **Entrée « écart au début de vie » pour le réseau (`delta`)** : gagne sur les 3 plis mesurés ensemble (19,14 contre 19,90, 2 plis sur 3). Mélangée à la référence enrichie (`delta` + `gb_delta_long`) : 18,66 contre 19,90 (3/3). **Plis 3 et 4 non faits.**
- **Interruption à 9 h 44** : les deux calculs en arrière-plan ont été arrêtés faute de mémoire. Deux calculs gourmands tournaient en même temps (entrées `delta` sur la carte graphique et référence enrichie sur le processeur). Perdus : `delta` plis 3 et 4, `gb_delta_long` pli 4, et toutes les combinaisons `d_*` (aucune faite).

### 5. Choix du modèle final (écrit le 2026-12-02 vers 10 h 05, avant toute lecture du test)

Derniers essais (5 plis) : réseau avec écarts au début de vie (`delta`, 3 graines) 19,49 ; `d_ema099` 19,38 ; `d_moyen` 19,42 ; `d_gru2` 19,54 ; référence enrichie `gb_delta_long` 20,14.

| Mélange | RMSE « façon test » | contre `ref` |
|---|---|---|
| 3 parts `delta` + 2 parts `gb_delta_long` | 18,71 | 5/5 |
| `d_ema099` + `gb_delta_long` | 18,77 | 5/5 |
| **`delta` + `gb_delta_long` (parts égales)** | **18,78** | **5/5** |
| 3 réseaux + `gb_delta_long` | 18,78 | 5/5 |

Les écarts entre ces mélanges (au plus 0,15) sont dans le bruit : on retient le plus simple, **`delta` + `gb_delta_long` à parts égales**.

Évalués **une seule fois** sur le test, liste fermée :
1. `delta+gb_delta_long` : le modèle final ;
2. `delta` (5 graines) et `gb_delta_long` : ses deux moitiés ;
3. `ref` (5 graines) : le réseau d'hier, erreur de taux corrigée ;
4. `baseline` : la référence d'origine (doit redonner 21,67, ce qui contrôle la chaîne).

Critère A : prédictions brutes. Critère B, toujours signalé : prédictions plafonnées à la plus grande RUL du test de chaque jeu.

### 6. Évaluation finale sur le test (2026-12-02, 10 h 05 à 10 h 08, une seule fois)

Liste de la section 5, 707 moteurs. La référence d'origine redonne exactement 21,67 : la chaîne est contrôlée.

| Critère A (prédictions brutes), RMSE | FD001 | FD002 | FD003 | FD004 | Total | Score PHM08 | Biais |
|---|---|---|---|---|---|---|---|
| Référence d'origine | 15,91 | 23,67 | 16,61 | 23,23 | 21,67 | 8 897 | −0,3 |
| Réseau d'hier, erreur de taux corrigée (5 graines) | 17,18 | 19,74 | 18,33 | 19,41 | 19,08 | 8 463 | +2,0 |
| Réseau avec écarts au début de vie (5 graines) | 16,74 | 19,15 | 18,10 | 18,35 | 18,40 | 8 435 | +1,6 |
| Référence enrichie (Gradient Boosting) | 13,24 | 20,27 | 14,92 | 20,24 | 18,72 | 6 066 | −0,3 |
| **Modèle final : moyenne des deux** | **14,30** | **19,14** | **15,94** | **18,59** | **17,90** | **5 998** | **+0,7** |

Critère B (prédictions plafonnées à la plus grande RUL du test de chaque jeu, **information tirée du test**) : modèle final 17,76 ; réseau avec écarts 17,91 ; référence enrichie 18,70 ; réseau d'hier 18,59 ; référence d'origine 21,63. B n'apporte presque rien au modèle final : le choix entre A et B ne change pas les conclusions.

Erreur absolue moyenne selon la RUL réelle (`reports/figures/erreur_selon_vols_restants.png`, `scripts/graphe_erreur.py`) :

| RUL réelle | 6-25 | 26-45 | 46-65 | 66-85 | 86-105 | 106-125 | 126-145 | 146-195 |
|---|---|---|---|---|---|---|---|---|
| Moteurs | 143 | 69 | 69 | 83 | 103 | 90 | 64 | 86 |
| Référence d'origine | 4,2 | 6,8 | 12,0 | 19,4 | 17,6 | 15,2 | 15,2 | 37,7 |
| Modèle final | 2,5 | 4,1 | 8,1 | 14,3 | 15,7 | 17,4 | 12,1 | 26,8 |

Repérage des moteurs urgents (157 moteurs à moins de 30 cycles de la panne) :

| | Référence d'origine | Modèle final |
|---|---|---|
| Annoncés à moins de 30 cycles | 142 | 149 |
| Annoncés à moins de 45 cycles | 155 | 157 (tous) |
| Fausses alertes (plus de 60 cycles réels, annoncés à moins de 30) | 0 | 0 |
| Pire surestimation sur un moteur urgent | +32 cycles | +17 cycles |
| Erreur absolue : moyenne / médiane (tous les moteurs) | 15,4 / 10,8 | 12,2 / 7,1 |

### 7. Le modèle final

Moyenne à parts égales de :

- **le réseau CNN 1D + GRU** (12 066 paramètres, 5 graines moyennées, 4 passages), réglage `g09-09`, historique de 120 cycles, avec en plus, pour chaque capteur, son écart à la moyenne des 20 premiers cycles connus du moteur ;
- **un Gradient Boosting** sur les statistiques des 10, 30, 60 et 120 derniers cycles des mêmes entrées (600 itérations, taux 0,04, plafond 150).

Refaire : `scripts/campaign.py final --variants delta,gb_delta_long --seeds 0,1,2,3,4 --device cuda`, puis `scripts/campaign.py test-report --variants delta+gb_delta_long`.

### Réserves

- Tous les choix ont été faits sur la validation, mais **le test avait déjà été regardé** (entraînement du 2026-12-01 et diagnostic de départ) : ce 17,90 est un peu moins neutre qu'un tout premier essai.
- Environ 70 variantes ont été comparées sur les mêmes plis : le meilleur chiffre de validation est un peu flatteur. Le mélange retenu gagne toutefois sur les 5 plis et le test le confirme.
- La tête « mode de panne » n'a pas changé (71,6 % en validation avec les écarts, 71,7 % avant) et n'a pas été réévaluée sur le test ; le modèle final ne l'améliore pas.
- Les données sont simulées : rien ne dit que ces chiffres tiennent sur de vrais moteurs.

### Pistes non essayées

Autres écarts au début de vie (nombre de cycles de départ), autres familles de modèles dans le mélange, recherche évolutive sur les nouveaux leviers, étiquette de mode de panne par moteur.
