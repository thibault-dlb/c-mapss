# Troisième campagne : une note où la précision compte surtout près de la panne (à partir du 2026-12-03, 11 h 40)

Demande de l'utilisateur : « plus on se rapproche de la fin de vie d'un moteur, plus la précision compte. […] quand on dit que le moteur a genre 150 vols restants, alors qu'en réalité il en reste 200, on s'en fout un peu […]. Mais s'il lui en reste 3 et qu'on dit 5, là ça va être très grave. Ou s'il lui en reste 5 et qu'on dit 3, ça va être grave aussi, mais un peu moins. » Carte blanche pour utiliser le PC et entraîner. Les trois choix de réglage ont été laissés à Claude (facteur 2 pour « trop annoncé » accepté par l'utilisateur).

## La note (fixée ici, avant tout calcul)

Pour une annonce `P` quand il reste réellement `R` vols (`P` négatif ramené à 0) :

    gravité = côté × importance × ((P − R) / (R + 10))²
    importance = 1 / (1 + (m / 20)²),   m = min(R, P)
    côté = 2 si P > R (trop annoncé), 1 sinon

- L'erreur est rapportée aux vols restants (+10 pour ne pas diviser par presque zéro).
- L'importance est divisée par deux à 20 vols de la panne. Elle regarde **le plus proche de la panne entre la réalité et l'annonce** : sans cela, annoncer 10 à un moteur qui en a encore 200 serait presque gratuit.
- Trop annoncer compte double.

**Note d'un modèle = 100 × racine de la gravité moyenne** (plus petit = meilleur).

| Réel → annoncé | 200 → 150 | 5 → 3 | 50 → 70 | 50 → 30 | 3 → 5 | 200 → 10 | 5 → 50 |
|---|---|---|---|---|---|---|---|
| Gravité (3 → 5 = 100) | 2 | 38 | 66 | 74 | 100 | 1 415 | 36 600 |

**En validation** : cycles à partir du 30e dont la vraie RUL est entre **0** et 195 (les derniers vols comptent, contrairement à la mesure précédente qui commençait à 6) ; chaque moteur pèse autant ; moyenne des 5 plis. **Au test** : une annonce par moteur ; le test ne descend pas sous 6 vols restants.

**Chiffres lisibles suivis à côté** : écart moyen quand il reste 20 vols ou moins ; part des cas à 30 vols ou moins annoncés avec plus de 10 vols de trop ; part des fausses alertes (plus de 100 vols restants, moins de 30 annoncés) ; RMSE habituel (RUL 6 à 195).

## Protocole (fixé avant le premier calcul)

- Tri sur le découpage A ; confirmation sur B et C ; **le test sera lu une seule fois à la fin**, avec une liste fermée et une règle écrites avant. Ce sera sa quatrième lecture. Il n'a jamais été mesuré avec cette note.
- Référence : le modèle officiel (mélange de 8, 15,95 de RMSE).
- Avant d'entraîner quoi que ce soit : mesurer la référence, puis la **recaler** (corriger ses annonces par une fonction croissante, apprise à pli exclu). De nouveaux entraînements ne valent la peine que s'ils battent la référence recalée.
- **Règle d'adoption** : un modèle « fin de vie » n'est retenu que s'il baisse la note d'au moins 10 % par rapport au modèle officiel sur B et sur C, avec un intervalle à 95 % de l'écart entièrement favorable, et s'il reste meilleur au test avec la même condition d'intervalle. Le modèle officiel reste la référence en RMSE : on aurait alors deux modèles, un par usage.

## Résultats

### 1. Référence (2026-12-03, 11 h 50), avant tout entraînement

| Note A (plus petit = meilleur) | A | B | C (découpages) |
|---|---|---|---|
| modèle officiel (mélange de 8) | 12,19 | 12,23 | 12,61 |
| version 2, reconstituée | 12,36 | 12,33 | 12,71 |
| modèle officiel recalé | 8,88 | 8,94 | 9,23 |

Les cycles où il reste 5 vols ou moins portent 59 % de la note A du modèle officiel ; à 3 vols réels, son annonce médiane est 5,4.

### 2. Décisions de l'utilisateur (2026-12-03, midi), avant les entraînements

- **Deux versions menées en parallèle.** **Note A** : celle définie plus haut, en suivant à part les cycles à 5 vols ou moins. **Note B (« plancher à 5 »)** : avant de calculer la gravité, tout nombre inférieur à 5, réel ou annoncé, est remplacé par 5. En dessous de 5 vols la décision est la même (maintenance tout de suite) ; annoncer davantage reste une faute. Les cas à 5 vols ou moins ne sont **pas** retirés.
- **Chiffres suivis** : pour A, l'écart moyen à 5 vols ou moins ; pour B, la part des moteurs à 5 vols ou moins annoncés à plus de 5 (« maintenances urgentes ratées ») ; pour les deux, les chiffres lisibles de la section « La note » et la zone de 6 à 30 vols.
- **Objectif élargi** : savoir **jusqu'où on peut aller**. En plus des modèles : courbe d'apprentissage (la note quand on retire des moteurs), ressemblance des erreurs entre modèles de familles différentes, et erreur selon les vols restants.
- L'oral est passé et le rapport envoyé : **le diaporama n'est plus mis à jour** ; le rapport le sera à la fin et peut dépasser 10 pages.
- Carte blanche pour le PC et les entraînements ; notification aux jalons ; les questions sous forme de choix multiples.
- La règle d'adoption et le protocole (test lu une seule fois, pour les deux versions à la fois) restent ceux écrits plus haut.

### 3. Première série : les modèles du mélange réentraînés avec la gravité comme faute (12 h 35, découpage A)

16 entraînements (8 réglages × 2 versions), 5 plis, aucun échec. Notes des annonces **recalées** (la fonction de recalage de chaque pli apprise sur les autres).

| Version A | note | écart ≤ 5 vols | urgences ratées | écart 6-30 | RMSE brut |
|---|---|---|---|---|---|
| modèle officiel, brut | 12,19 | 3,16 | | | 16,78 |
| modèle officiel, recalé | 8,88 | 1,72 | 11,8 % | 3,52 | |
| meilleur seul : XGBoost (`ga_xgb_fin`) | 6,87 | 1,22 | 7,0 % | 2,36 | 20,85 |
| **mélange choisi sur la note** | **6,32** | **1,16** | **5,9 %** | **2,14** | 20,57 |

| Version B (plancher à 5) | note | urgences ratées | écart 6-30 |
|---|---|---|---|
| modèle officiel, brut | 9,14 | | |
| modèle officiel, recalé | 7,21 | 33,3 % | 3,09 |
| meilleur seul : perceptron (`gb_mlp`) | 6,03 | 14,4 % | 2,17 |
| **mélange choisi sur la note** | **5,53** | **13,0 %** | **2,02** |

« Urgences ratées » : part des cas à 5 vols ou moins annoncés à plus de 5. Contre le modèle officiel recalé : A −28,9 % [IC 95 % : −32,4 ; −25,4], B −23,4 % [−27,5 ; −19,5]. Entraîner avec la gravité apporte donc bien plus que le seul recalage. Les mélanges sont choisis sur A (chiffres un peu flatteurs, à confirmer sur B et C).

Deux observations : le meilleur XGBoost seul bat les réseaux, alors qu'il pesait peu dans la version précédente ; le mélange de la version B reprend aussi des modèles entraînés avec la note A.

### 4. Première vague de recherches de réglages (12 h 37 à 15 h)

XGBoost (A, 40 réglages), perceptron (A 62, B 64), meilleurs refaits sur les 5 plis. Deux réglages XGBoost ont échoué (poids par moteur incompatibles avec l'objectif maison) : corrigé. Notes recalées, découpage A.

| | avant | après |
|---|---|---|
| XGBoost, version A | 6,87 | 6,70 |
| perceptron, version A | 6,87 | 6,40 |
| perceptron, version B | 6,03 | 5,61 |
| **mélange, version A** (officiel recalé : 8,88) | 6,32 | **6,10** (−31,3 % [−35,1 ; −27,7]) |
| **mélange, version B** (officiel recalé : 7,21) | 5,53 | **5,29** (−26,7 % [−30,9 ; −22,7]) |

Mélange B : 12,6 % d'urgences ratées (officiel recalé : 33,3 %), écart moyen de 6 à 30 vols : 1,90 (3,09). Les réglages retenus poussent le côté « trop annoncé » plus fort que la note (jusqu'à ×3 à l'entraînement).

Arbitre (petit réseau combinant les modèles du mélange, appris avec la gravité) : A 6,04 contre 6,10, B 5,40 contre 5,29. Gain nul à négligeable : non retenu pour l'instant.

### 5. Recherches sur les réseaux à fenêtres (15 h 10 à 17 h 47)

A : 53 réglages, meilleur seul 6,63 (avant 7,21), souvent avec deux couches de mémoire et une part d'erreur au carré ajoutée. B : 62 réglages, meilleur seul 5,77 (avant 6,31). Mélanges recalés : **A 6,01** (6,10), **B 5,24** (5,29). Aucun échec, mémoire stable.

### 6. Jusqu'où peut-on aller ? et une correction sur la version B (18 h 30, découpage A)

**Courbe d'apprentissage** (meilleurs réglages A de quatre familles, nombre de pas d'apprentissage gardé) : note A moyenne 11,31 avec 71 moteurs, 8,39 (142), 7,45 (284), 6,93 (425), 6,77 (567). Avec une infinité de moteurs, l'extrapolation dépend de la forme supposée : de 5,1 à 6,5 (note B : de 4,4 à 5,7, contre 5,94). Plus de données aiderait donc un peu à beaucoup (4 à 25 %), sans qu'on puisse trancher avec 567 moteurs au plus.

**Ressemblance des erreurs** entre cinq familles (réseau à fenêtre, toute la vie, attention, perceptron, XGBoost) : corrélation 0,73 en moyenne jusqu'à 30 vols, 0,85 au-delà. Elles butent largement sur les mêmes moteurs : l'essentiel de l'erreur restante ne vient pas du choix du modèle. À 5 vols ou moins, chaque famille annonce plus de 5 dans environ 6 % des cas, toutes à la fois dans 1,3 %.

**Correction sur la version B.** Les « urgences ratées » avaient été présentées pour B (33 % → 12,5 %) sans dire que le mélange **A fait mieux : 5,5 %**. La note B pardonne d'annoncer 5,5 ou 7 à un moteur qui n'en a plus que 3 : son modèle colle ses annonces de fin de vie à 5, juste au bord du seuil. Elle ne rend donc pas la décision meilleure, contrairement à ce qui avait été avancé.

| Intervenir dès que l'annonce est ≤ S : urgences (≤ 5 vols) ratées / déclenchées avec plus de 20 vols restants | S = 5 | S = 8 | S = 12 |
|---|---|---|---|
| modèle officiel brut | 43,2 % / 0,00 % | 15,8 % / 0,01 % | 3,6 % / 0,03 % |
| officiel recalé (A) | 11,8 % / 0,01 % | 3,3 % / 0,03 % | 0,6 % / 0,08 % |
| nouveau mélange A | 5,5 % / 0,04 % | 0,4 % / 0,05 % | 0,0 % / 0,08 % |
| nouveau mélange B | 12,5 % / 0,03 % | 0,4 % / 0,05 % | 0,0 % / 0,08 % |

Avec une petite marge (intervenir à 8 vols annoncés), le nouveau mélange ne rate que 0,4 % des urgences, avec 0,05 % de déclenchements trop tôt (validation, mélange choisi sur ce découpage).

### 7. Recherches sur les modèles à toute la vie (3 décembre, 18 h 30 à 21 h 49), et choix de continuer sur A

A : 56 réglages, meilleur seul 6,82 (avant 7,18). B : 77 réglages, meilleur seul 5,60 (avant 6,35). Aucun échec. Mélanges recalés : **A 5,90** (6,01 ; −33,6 % [−37,4 ; −29,8] contre l'officiel recalé ; urgences ratées 5,3 %, écart de 6 à 30 vols 1,95), B 5,16 (5,24). Le mélange A reprend un modèle entraîné pour B (convolutions sur toute la vie) avec le plus gros poids.

Question posée à l'utilisateur après la correction sur B ; réponse : **continuer sur A seule**. B reste dans le rapport comme essai qui n'a pas tenu sa promesse ; les modèles déjà entraînés pour B restent disponibles pour le mélange A. Le PC est ensuite resté inactif jusqu'au 5 décembre au matin, en attente de cette réponse.

### 8. Fin des recherches, mélange figé et règle précisée (5 décembre, 10 h 20), avant toute confirmation

**Attention (A).** 33 réglages, aucun échec, meilleurs sur 5 plis autour de 7,0 : le mélange choisi sur la note ne change pas (aucun de ces modèles n'y entre). Les gains par série s'étaient réduits (6,32, 6,10, 6,01, 5,90, puis rien) : **les recherches s'arrêtent là**.

**Mélange figé** (`docs/campagne3_liste.json`, réglages dans `docs/campagne3_modeles.json`), neuf modèles, moyenne pondérée sur 23 parts puis recalage :

| modèle | famille | parts |
|---|---|---|
| `xseqgb_76d37e9b` | convolutions sur toute la vie (trouvé pour B) | 7 |
| `xmlpga_66095725` | perceptron sur variables résumées | 4 |
| `xwnetga_e46bc27c` | réseau à fenêtre | 3 |
| `xseqga_59a99313` | convolutions sur toute la vie | 3 |
| `xxgbga_06e420f1` | XGBoost | 2 |
| `ga_xgb_fin`, `xxgbga_42016faf` | XGBoost | 1 + 1 |
| `xwnetga_2cdff934` | réseau à fenêtre | 1 |
| `xmlpgb_7fb0a319` | perceptron (trouvé pour B) | 1 |

Découpage A (celui du choix, donc flatteur) : note **5,90** contre 8,88 pour l'officiel recalé (−33,6 % [−37,4 ; −29,8]).

**Règle précisée avant de calculer B et C.** La règle d'adoption dit « par rapport au modèle officiel » sans préciser brut ou recalé : elle sera appliquée contre **l'officiel recalé**, la référence la plus exigeante (l'écart contre le brut sera aussi affiché). Au test : même condition, une seule lecture, quatre annonces mesurées dans la même passe (officiel brut, officiel recalé, mélange retenu recalé, et le détail par seuil d'intervention) ; aucune retouche après.

**Étapes restantes** : les neuf modèles sur les découpages B et C (une graine, comme sur A) ; confirmation ; entraînement sur tous les moteurs avec 5 graines, recalage appris sur toutes les prédictions de validation du découpage A ; lecture du test.

### 9. Confirmation sur les découpages B et C (5 décembre, 10 h 58)

90 entraînements (9 modèles × 2 découpages × 5 plis), aucun échec. Le mélange figé (section 8) est recalé à pli exclu sur chaque découpage.

| Note A (plus petit = meilleur) | A (choix) | B | C |
|---|---|---|---|
| modèle officiel, brut | 12,19 | 12,23 | 12,61 |
| modèle officiel, recalé | 8,88 | 8,94 | 9,23 |
| **mélange de fin de vie, recalé** | **5,90** | **6,01** | **6,00** |
| écart contre l'officiel recalé [IC 95 %] | −33,6 % [−37,4 ; −29,8] | **−32,8 % [−36,6 ; −29,2]** | **−35,0 % [−38,5 ; −31,3]** |

| Découpage B / C | officiel brut | officiel recalé | mélange de fin de vie |
|---|---|---|---|
| écart moyen à 5 vols ou moins | 3,13 / 3,22 | 1,72 / 1,76 | 1,10 / 1,10 |
| urgences ratées (≤ 5 vols annoncés à plus de 5) | 42,4 / 43,9 % | 12,2 / 10,7 % | 5,2 / 5,3 % |
| écart moyen de 6 à 30 vols | 2,58 / 2,62 | 3,55 / 3,69 | 1,99 / 1,99 |
| à 30 vols ou moins, plus de 10 vols de trop | 2,62 / 2,63 % | 0,60 / 0,88 % | 0,05 / 0,04 % |
| fausses alertes | 0,05 / 0,04 % | 0,05 / 0,05 % | 0,06 / 0,06 % |
| RMSE des annonces mesurées | 16,85 / 16,86 | 20,24 / 20,26 | 20,45 / 20,41 |

La règle d'adoption (au moins 10 % de mieux que l'officiel recalé sur B et sur C, intervalle entièrement favorable) est **remplie en validation**. Presque pas d'écart entre le découpage du choix et les deux autres : le choix a peu flatté. Le prix en RMSE vient surtout du **recalage lui-même** (il porte l'officiel de 16,8 à 20,2) ; la correction de lecture précédente (« 19,6 contre 16,8 ») comparait les annonces brutes du mélange.

Étape suivante : entraînement sur tous les moteurs (5 graines), puis la lecture unique du test.

### 10. Lecture unique du test (5 décembre, 11 h 27) : le modèle de fin de vie est retenu

Entraînement sur tous les moteurs : 45 modèles (9 × 5 graines), aucun échec. Une seule lecture, sur la liste fermée de la section 8 (`docs/campagne3_resultat_test.json`). 707 moteurs, une annonce chacun ; aucun n'a moins de 6 vols restants.

| Test | officiel brut | officiel recalé | **fin de vie, recalé** |
|---|---|---|---|
| note A | 8,95 | 8,41 | **5,14** |
| écart contre l'officiel brut [IC 95 %] | | −6,1 % [−15,8 ; +8,4] | **−42,5 % [−52,3 ; −29,0]** |
| écart contre l'officiel recalé | | | **−38,8 % [−46,0 ; −30,6]** |
| écart moyen, 6 à 30 vols | 2,06 | 3,11 | **1,50** |
| écart moyen, 31 à 100 vols | 8,71 | 7,60 | **6,84** |
| écart moyen, plus de 100 vols | **17,0** | 23,2 | 23,2 |
| RMSE / écart moyen / médian | **15,95** / 10,2 / 5,0 | 18,53 / 12,2 / 6,4 | 18,68 / 11,6 / 5,3 |
| à 30 vols ou moins, plus de 10 vols de trop (sur 159) | 2 | 1 | **0** |
| fausses alertes | 0 | 0 | 0 |

| Moteurs à 12 vols ou moins repérés (sur 71) / déclenchés avec plus de 30 vols | brut | recalé | fin de vie |
|---|---|---|---|
| intervenir dès 12 annoncés | 53 / 0 | 64 / 0 | 65 / 0 |
| intervenir dès 20 annoncés | 69 / 0 | 70 / 0 | **71 / 0** |
| intervenir dès 30 annoncés | 71 / 4 | 71 / 7 | 71 / 7 |

**Règle d'adoption remplie** : au moins 10 % de mieux que l'officiel recalé sur B (−32,8 %), sur C (−35,0 %) et au test (−38,8 %), intervalles entièrement favorables. Conformément à la règle, il y a désormais **deux modèles, un par usage** : l'officiel (15,95 de RMSE) pour la planification, celui de fin de vie pour les derniers vols.

Lecture honnête :

- Au test, **recaler l'officiel n'apporte presque rien** (−6 %, incertain) : l'essentiel du gain du recalage en validation venait des 5 derniers vols, absents du test. Le gain du nouveau mélange vient donc de l'apprentissage avec la gravité.
- Il est meilleur que l'officiel brut de 6 à 100 vols restants, moins bon au-delà de 100.
- Aux seuils d'intervention, la différence avec l'officiel **recalé** est d'un moteur sur 71 : pour la seule question « intervenir ou non », une simple correction de lecture de l'ancien modèle fait presque aussi bien au test. La validation, qui inclut les 5 derniers vols et beaucoup plus de cas, montre un écart plus net (0,4 % contre 3,5 % d'urgences ratées à 8 annoncés).
- La note au test (5,14) est plus basse qu'en validation (5,9 à 6,0) parce que les cas les plus sévères (0 à 5 vols) n'y sont pas.
- Quatrième lecture du test ; la note a été définie par nous.

## Conclusion de la campagne : jusqu'où peut-on aller ?

Avec les moteurs disponibles, le palier est autour de **5,9 à 6,0** en validation (point de départ : 12,2). Les dernières séries de recherches ne donnaient plus rien ; les familles de modèles se trompent largement sur les mêmes moteurs (corrélation 0,73 à 0,85) ; l'extrapolation de la courbe d'apprentissage laisse espérer, pour un modèle seul et avec beaucoup plus de moteurs, entre environ 5,4 et 6,5 à 20 000 moteurs (5,1 à 6,5 à l'infini) contre 6,8 aujourd'hui, sans qu'on puisse trancher. La perfection (0) est hors d'atteinte avec ces données : une partie de l'incertitude vient des capteurs eux-mêmes.
