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
