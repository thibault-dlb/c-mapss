# Deuxième campagne d'amélioration (2026-12-02 au soir à 2026-12-03 matin)

**Résultat : 15,95 de RMSE sur le test (avant : 17,90), avec une moyenne pondérée de 8 modèles.** Détail en sections 11 à 13.

Accord de l'utilisateur : « Tu fais tout ce que tu veux, réfléchis bien à toutes les possibilités d'amélioration. Tu peux faire tous les tests aussi longs que tu veux sur ce PC. L'objectif, c'est d'atteindre le meilleur score que tu peux. » Commits, push et notifications aux jalons.

Point de départ : le modèle final de la première campagne (`amelioration.md`), RMSE 17,90 sur le test, 18,78 en validation « façon test ».

## Protocole (fixé avant le premier essai)

- **Mesure principale** : la même qu'à la première campagne. Validation « façon test » : chaque moteur pèse autant ; cycles à partir du 30e dont la vraie RUL est entre 6 et 195 ; RMSE moyen sur les 5 plis.
- **Trois découpages des moteurs en 5 plis** : A (graine 42, celui de la première campagne) sert à trier les pistes ; B (graine 7) et C (graine 2024) n'ont jamais servi et ne servent qu'à **confirmer** les candidats retenus sur A. Un gain visible seulement sur A est considéré comme un artefact de sélection.
- **Garde-fou** : le même RMSE sur les RUL 6 à 125 (moteurs qui se dégradent déjà) ne doit pas empirer. Un gain venu seulement des moteurs encore sains ne compte pas.
- **Incertitude** : écart entre deux modèles accompagné d'un intervalle à 95 % par rééchantillonnage des moteurs (mêmes moteurs, mêmes cycles pour les deux).
- **Pas d'arrêt précoce** : nombre de passages fixé d'avance, le même en validation et à l'entraînement final (la première campagne avait un écart entre les deux).
- **Interdits** : se servir du test pour choisir quoi que ce soit ; entraîner ou adapter un modèle sur les trajectoires de test, même sans les réponses ; poser des plafonds par flotte tirés des réponses du test.
- **Test** : lu **une seule fois à la toute fin**, avec une liste de modèles fermée et écrite avant. Ce sera la troisième lecture du test (2026-12-01 et 2026-12-02 matin) : le chiffre sera un peu moins neutre qu'un premier essai.
- **Règle pour changer le résultat officiel** (annoncée à l'utilisateur et acceptée) : gain d'au moins 0,3 en validation, confirmé au test. Alors rapport, diaporama et tableau de bord sont mis à jour ; sinon 17,90 reste officiel et cette campagne devient une annexe.

## Pistes prévues

1. **Âge du moteur** (nombre de vols déjà effectués) : connu au test, absent des deux modèles pour les historiques de plus de 120 cycles.
2. **Méthodes à arbres** : plus de variables (historique complet, moyennes lissées, indicateur d'usure), LightGBM, XGBoost, CatBoost, réglages recherchés.
3. **Modèle séquentiel sur toute la vie** : il lit l'historique entier et prédit à chaque cycle, au lieu d'une fenêtre de 120 cycles.
4. **Réseau à fenêtre** : étirement du temps, force du décalage, durée d'entraînement, sorties sous forme de distribution, tailles.
5. **Méthode par ressemblance** (gagnante du concours PHM08).
6. **Après prédiction** : cohérence dans le temps (les prédictions passées du même moteur), combinaison apprise des modèles.
7. Estimation d'une fourchette, et version « prudente » pour le score de sécurité PHM08.

## Résultats

### 1. Première vague (2026-12-02 au soir, découpage A, 1 entraînement par modèle)

**Le nombre de vols déjà réalisés** (demandé aussi par l'utilisateur) :

| Modèle | sans | avec | écart [IC 95 %] | plis gagnés |
|---|---|---|---|---|
| réseau à fenêtre (4 passages) | 19,53 | 17,96 | −1,57 [−1,97 ; −1,20] | 5/5 |
| réseau à fenêtre (8 passages) | 20,49 | 18,61 | −1,88 [−2,43 ; −1,36] | 4/5 |
| modèle séquentiel sur toute la vie | 21,97 | 18,96 | −3,01 [−3,46 ; −2,60] | 5/5 |
| arbres de la première campagne | 20,19 | 19,21 | −0,98 [−1,17 ; −0,78] | 5/5 |

La première campagne reste reproduite : réseau 19,53 (alors 19,49), arbres 20,19 (alors 20,14).

**Arbres avec toutes les variables** (historique complet, moyennes lissées, niveau de départ, âge) : XGBoost 18,56, LightGBM 18,57, CatBoost 18,64, avec un net avantage sur les moteurs qui se dégradent (RUL 6-125 : environ 13,1 contre 15,1 pour le réseau). Perceptron : 27,4, mal réglé (à revoir).

**Mélanges** (aucun réentraînement) : réseau + XGBoost + modèle séquentiel 17,28, contre 18,93 pour l'ancien modèle final reconstitué. Poids appris : 17,25, pas mieux qu'une moyenne simple.

**Échec** : la cohérence dans le temps (moyenner la prédiction du jour avec les prédictions passées, diminuées du nombre de vols écoulés) dégrade l'erreur (17,28 → 18,05 ou pire). Les poids appris donnent un poids nul aux vols passés.

**Courbes** : le réseau à fenêtre est au mieux vers le 3e passage puis surapprend (17,07 → 18,31 au 8e, pli 0) ; le modèle séquentiel progressait encore à 60 passages.

### 2. Deuxième vague (découpage A)

| Essai | RMSE | RUL 6-125 |
|---|---|---|
| modèle séquentiel, 60 passages | 18,96 | 13,73 |
| 120 passages | 18,04 | 13,49 |
| 220 passages | 18,16 | 13,89 |
| convolutions dilatées, 150 passages | 18,43 | 14,04 |
| perceptron réparé (variable constante à l'entraînement ; brouillage mal adapté) | 18,78 | 16,29 |

**Échecs** : la méthode par ressemblance est nettement moins bonne (22,0 à 24,2 selon les réglages) ; la part des vols faits dans chaque condition de vol n'apporte rien (XGBoost 18,55 contre 18,56).

Mélange par sélection gloutonne sur les 26 modèles de ce stade : **17,13** sur A.

### 3. Première recherche de réglages : modèle séquentiel (interrompue)

Lancée pour 100 minutes, arrêtée au bout d'environ 60 par Claude Code, qui a jugé la mémoire du PC critiquement basse (le serveur du tableau de bord a été arrêté en même temps). La cause n'est pas établie : après l'arrêt, 10,3 Go de RAM étaient libres, aucun processus Python ne restait, et Windows n'avait enregistré aucune alerte de mémoire. La recherche note désormais la mémoire libre après chaque variante.

39 réglages ont été jugés sur les plis 0 et 1 (3 départs et 36 variantes), sans échec. Les valeurs sur ces deux plis ne se comparent pas à celles des 5 plis.

| Réglage (plis 0 et 1) | RMSE |
|---|---|
| meilleur départ : 120 passages | 17,06 |
| meilleure variante : 120 passages, 96 états cachés, noyau 3 | **16,49** |
| deuxième : convolutions dilatées, 150 passages, noyau 3 | 16,97 |

**Rien n'est acquis** : c'est le meilleur de 39 essais, sur 2 plis et une seule graine, donc un chiffre optimiste. La vérification des meilleurs réglages sur les 5 plis n'a pas eu lieu. La recherche reprend où elle en était (les entraînements faits ne sont pas refaits).

### 4. Point d'étape le 2026-12-02 à 22 h 35 (découpage A, 5 plis)

| | RMSE | Écart moyen (vols) | RUL 6-125 | RUL 6-65 | RUL 6-25 |
|---|---|---|---|---|---|
| ancien modèle final reconstitué | 18,93 | 13,4 | 10,2 | 5,5 | 2,9 |
| meilleur modèle seul (réseau à fenêtre avec l'âge) | 17,96 | 12,0 | 9,5 | 4,4 | 2,9 |
| meilleur mélange (sélection gloutonne, 27 modèles) | **16,98** | **11,3** | 8,3 | 3,8 | 2,6 |

Les colonnes « RUL » donnent l'écart moyen en valeur absolue sur ces plages. Le mélange passe de 17,13 à 16,98 depuis que le perceptron réparé et l'essai avec les conditions de vol sont dans la liste. Chiffres **non confirmés** sur les découpages B et C, et un peu optimistes (le mélange est choisi sur A). Test non lu.

### 5. Recherche de réglages : modèle séquentiel (terminée à 23 h 34)

98 variantes jugées sur les plis 0 et 1 (150 minutes en deux fois), puis les 8 meilleures refaites sur les 5 plis. Aucun échec ; à la reprise, aucune attente de mémoire, et la mémoire du processus est restée stable (environ 3,5 Go, 9 Go libres). 15 variantes étaient des doublons écrits différemment : la recherche les reconnaît désormais.

| Modèle (5 plis) | RMSE |
|---|---|
| meilleur départ : GRU, 120 passages | 18,04 |
| GRU, 120 passages, 96 états cachés, noyau 3 | 17,69 |
| convolutions dilatées, 250 passages, noyau 3, lots de 12 moteurs | **17,55** |

Comme attendu pour le meilleur d'un grand nombre d'essais, le gain mesuré sur 2 plis fond en partie sur 5 (GRU ci-dessus : −0,57 puis −0,35).

Avec ces modèles (35 au total), le meilleur mélange descend à **16,90** (écart moyen 11,2 vols ; moyenne de 30 sélections : 16,94).

### 6. Recherche de réglages : réseau à fenêtres avec l'âge (terminée le 2026-12-03 vers 1 h 50)

139 réglages différents essayés sur les plis 0 et 1 (120 minutes), puis les 8 meilleurs refaits sur les 5 plis. Un seul échec : un réglage trop gros pour la carte graphique, retenté quatre fois sans succès puis laissé de côté. La mémoire du PC est restée stable (environ 3,3 Go pour le processus, 9,5 Go libres).

| Modèle | RMSE, plis 0 et 1 | RMSE, 5 plis |
|---|---|---|
| départ : réseau à fenêtres avec l'âge, 4 passages | 17,13 | 17,96 |
| meilleur réglage trouvé | 16,33 | **17,38** |

Le meilleur réglage (`xwnet_1760a817`) change, par rapport au départ : 6 passages au lieu de 4, un pas d'apprentissage trois fois plus petit (0,001), un étirement aléatoire du temps (0,2), du bruit ajouté aux entrées (0,2) et un poids qui rééquilibre les moteurs courts et longs (0,5). Les 8 finalistes partagent l'étirement du temps et ce rééquilibrage, et gardent l'âge en entrée.

Avec ces modèles (43 au total), le mélange sur le découpage A :

| | RMSE | Écart moyen (vols) | RUL 6-125 | RUL 6-65 | RUL 6-25 |
|---|---|---|---|---|---|
| ancien modèle final reconstitué | 18,93 | 13,4 | 10,2 | 5,5 | 2,9 |
| meilleur modèle seul | 17,38 | 11,7 | 8,8 | 4,1 | 2,8 |
| meilleur mélange (sélection gloutonne) | **16,82** | **11,2** | 8,2 | 3,7 | 2,5 |

Moyenne de 30 sélections : 16,86. Le meilleur modèle seul progresse beaucoup (−0,58), le mélange beaucoup moins (16,90 → 16,82) : il tirait déjà une partie de ce gain de la variété des modèles. Chiffres toujours **non confirmés** sur B et C ; test non lu.

### 7. Recherche de réglages : perceptron (terminée le 2026-12-03 vers 3 h)

138 réglages sur les plis 0 et 1 (60 minutes), les 8 meilleurs refaits sur les 5 plis. Aucun échec. Avant le lancement, un défaut qui aurait fait planter la recherche a été corrigé (plafond non écrit dans le réglage de départ).

| Modèle | RMSE, plis 0 et 1 | RMSE, 5 plis |
|---|---|---|
| départ : perceptron sur toutes les variables | 18,30 | 18,78 |
| meilleur réglage trouvé (`xmlp_d8de0352`) | 17,37 | **18,01** |

Les finalistes ont en commun : plus large (384), plus profond (4 blocs), pas d'apprentissage plus grand (0,004), valeurs extrêmes bornées à 4 écarts-types, et **la part des vols faits dans chaque condition de vol** en entrée (qui n'apportait rien aux arbres). Plusieurs de ces valeurs sont au bord de la grille : une deuxième recherche plus large est justifiée.

Mélange à 51 modèles : **16,81** (écart moyen 11,2 vols ; moyenne de 30 sélections : 16,83). Le perceptron gagne 0,77 seul, le mélange presque rien.

### 8. Correction apprise par-dessus le mélange : rejetée

Un petit modèle à arbres apprend, à pli exclu, à corriger le mélange à partir de l'âge, du désaccord entre modèles et des prédictions passées.

| (découpage A) | RMSE | RUL 6-125 | RUL 6-145 |
|---|---|---|---|
| mélange simple | 16,81 | 12,93 | 13,42 |
| corrigé, appris sur les cycles mesurés (RUL 6 à 195) | 16,58 | 12,59 | 13,23 |
| corrigé, appris sur tous les cycles (cible plafonnée à 175) | 16,71 | 13,12 | 13,84 |
| corrigé, appris sur tous les cycles (cible plafonnée à 195) | 17,25 | 13,92 | 14,92 |

Le gain de la première version est un **piège** : en n'apprenant que sur les cycles mesurés, la correction sait que la vraie RUL n'y dépasse jamais 195, une borne tirée du test pris dans son ensemble. Privée de cette information, elle ne gagne plus que 0,1 dans le meilleur cas et dégrade le garde-fou (RUL 6-125). Rejetée ; le mélange reste une moyenne pondérée.

### 9. Recherche de réglages : XGBoost (terminée le 2026-12-03 vers 4 h 10)

51 réglages sur les plis 0 et 1 (60 minutes), les 6 meilleurs refaits sur les 5 plis. Aucun échec. Meilleur : **18,24** (départ : 18,55), avec des fenêtres de statistiques plus courtes (5, 15, 40, 100 vols), un plafond de 165 et un pas d'apprentissage de 0,005. Mélange à 57 modèles : 16,81, soit aucun gain visible (−0,005).

Les arbres ont peu de poids dans le mélange et leurs réglages le font à peine bouger : les recherches prévues sur CatBoost et LightGBM passent après les réseaux.

### 10. Nouveau modèle : attention causale sur toute la vie (2026-12-03, 4 h 30 à 6 h 35)

Même principe que le modèle séquentiel, mais chaque vol peut regarder directement n'importe quel vol passé du moteur. 53 réglages sur les plis 0 et 1 (100 minutes), 8 refaits sur les 5 plis, aucun échec. Carte graphique très peu sollicitée.

| | RMSE, 5 plis |
|---|---|
| premier réglage non cherché | 18,07 |
| meilleur réglage (`xattn_da200cd8` : 150 passages, 1 bloc, 48 états, bruit 0,3) | **17,91** |

Seul, il reste derrière le réseau à fenêtres (17,38) et le séquentiel à convolutions (17,55). Dans le mélange il apporte une variété utile : **16,81 → 16,78** (écart moyen 11,1 vols ; moyenne de 30 sélections : 16,80), avec 65 modèles.

### 11. Fin de campagne : liste fermée et règle de décision, écrites avant la confirmation et avant le test

Échéance fixée par l'utilisateur le 2026-12-03 : tout arrêter à 10 h. Le deuxième tour de recherche sur le réseau à fenêtres a été coupé vers 7 h 20 (aucun gain visible : 16,32 contre 16,33 sur les plis 0 et 1).

**Mélange retenu sur A** (16,78 ; fichier `campagne2_liste_test.json`, réglages dans `campagne2_modeles.json`) :

| Modèle | Parts (sur 19) |
|---|---|
| réseau à fenêtres avec l'âge (`xwnet_1760a817`, `xwnet_63c24309`) | 3 + 3 |
| modèle séquentiel GRU (`xseq_e60a6ab4`) | 3 |
| modèle à attention (`xattn_da200cd8`) | 3 |
| perceptrons (`xmlp_b613d0ac`, `t_mlp_all`, `xmlp_d8de0352`) | 2 + 2 + 1 |
| XGBoost (`xxgb_dda70ddf`) | 2 |

Deux modèles du mélange glouton complet ont été retirés parce qu'ils coûtaient cher pour rien (16,781 avec 10 modèles, 16,782 avec 8).

**Règle, fixée maintenant :**

1. **Confirmation** sur les découpages B et C (5 plis, 1 graine) : le mélange doit battre l'ancien modèle final reconstitué (`w_delta+t_gb1`) d'au moins 0,3 sur chacun, sans dégrader le RMSE des RUL 6 à 125.
2. **Test**, lu une seule fois, avec la liste fermée ci-dessus (mélange et meilleur modèle seul, 5 graines) : le nouveau modèle devient officiel si le point 1 est tenu, si son RMSE total (prédictions brutes) est sous 17,90 et si l'intervalle à 95 % de l'écart avec l'ancien modèle (mêmes moteurs) est entièrement sous zéro.
3. Sinon, 17,90 reste le résultat officiel et cette campagne est une annexe.

### 12. Confirmation sur les découpages jamais utilisés (2026-12-03, 8 h 05)

100 entraînements (10 modèles, 5 plis, découpages B et C), aucun échec.

| Découpage | ancien final reconstitué | mélange de 8 | écart [IC 95 %] | plis gagnés | RUL 6-125 | écart moyen (vols) |
|---|---|---|---|---|---|---|
| A (a servi à choisir) | 18,93 | 16,78 | −2,14 [−2,49 ; −1,82] | 5/5 | 14,87 → 12,86 | 13,4 → 11,1 |
| **B** | 19,00 | **16,85** | −2,15 [−2,50 ; −1,81] | 5/5 | 14,94 → 12,96 | 13,4 → 11,2 |
| **C** | 19,17 | **16,86** | −2,31 [−2,66 ; −1,97] | 5/5 | 15,15 → 13,01 | 13,6 → 11,2 |

Le meilleur modèle seul confirme aussi (B : 17,57 ; C : 17,58) et reste derrière le mélange.

**Le point 1 de la règle est tenu.** L'optimisme dû au choix sur A est petit (environ 0,07), malgré plusieurs centaines de réglages essayés. Suite : entraînement final sur tous les moteurs (5 graines), puis lecture unique du test.

### 13. Lecture unique du test (2026-12-03, 8 h 23)

40 modèles finals (8 modèles × 5 graines) entraînés sur les 709 moteurs, puis une seule lecture, avec la liste fermée de la section 11. Détail complet : `campagne2_resultat_test.json`.

| Prédictions brutes, RMSE | FD001 | FD002 | FD003 | FD004 | Total | Score PHM08 | Biais | Écart moyen / médian |
|---|---|---|---|---|---|---|---|---|
| ancien modèle final (campagne 1) | 14,30 | 19,14 | 15,94 | 18,59 | 17,90 | 5 998 | +0,7 | 12,2 / 7,1 |
| meilleur modèle seul | 15,00 | 17,71 | 14,74 | 16,10 | 16,38 | 6 056 | +1,0 | 10,5 / 5,6 |
| **mélange de 8 modèles** | **13,89** | **17,57** | **13,38** | **15,91** | **15,95** | **4 852** | **+0,8** | **10,2 / 5,0** |

Écart du mélange avec l'ancien modèle, sur les mêmes 707 moteurs : **−1,95 [IC 95 % : −2,52 ; −1,43]**. Avec les prédictions plafonnées par jeu (information tirée du test) : 15,77 contre 17,76.

| RUL réelle | 6-25 | 26-45 | 46-65 | 66-85 | 86-105 | 106-125 | 126-145 | 146-195 |
|---|---|---|---|---|---|---|---|---|
| Moteurs | 143 | 69 | 69 | 83 | 103 | 90 | 64 | 86 |
| Écart moyen, ancien | 2,5 | 4,1 | 8,1 | 14,3 | 15,7 | 17,4 | 12,1 | 26,8 |
| Écart moyen, nouveau | **2,0** | **2,8** | **5,0** | **10,8** | **13,4** | **16,4** | **11,3** | **22,6** |

Moteurs urgents (157 à moins de 30 vols) : 152 annoncés à moins de 30 vols (avant : 149), 157 à moins de 45, aucune fausse alerte, pire surestimation +13 vols (avant : +17).

**La règle est tenue sur ses deux points : le mélange de 8 modèles devient le résultat officiel du projet.**

Réserves : c'est la troisième lecture du test (les deux premières les 2026-12-01 et 2026-12-02) ; l'entrée « âge » suppose que l'historique commence au premier vol du moteur ; le système est bien plus lourd que le précédent (8 modèles × 5 graines).

Refaire : `scripts/campaign2.py final --list docs/campagne2_liste_test.json --seeds 0,1,2,3,4`, puis `scripts/campaign2.py test-report --list docs/campagne2_liste_test.json`.
