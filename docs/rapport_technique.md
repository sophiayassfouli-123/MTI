# Rapport technique — Détection des bagages abandonnés

*ENSA Kénitra — Projet Multimédia et Traitement d'Image — Sujet n° 11*
*Rania Srir · Sophia Yassfouli · Bouchra Wissam · Meryem Benameur*

> Trame du rapport final. Les sections 1 à 5 décrivent la méthode implémentée ;
> la section 6 contient les résultats déjà mesurés sur la scène synthétique et
> les tableaux à compléter après exécution sur PETS 2006 et ABODA.

---

## 1. Problématique

Un bagage abandonné se définit par deux conditions simultanées : (1) un objet de type
bagage **immobile**, et (2) un **propriétaire** éloigné au-delà d'une distance donnée
pendant une durée donnée. Aucune des deux briques classiques ne suffit seule :

* la soustraction de fond détecte « ce qui a changé et ne bouge plus » mais confond
  bagages, ombres persistantes, reflets et personnes immobiles ;
* un détecteur d'objets reconnaît un sac mais ne sait ni s'il est posé, ni à qui il
  appartient.

Notre approche hybride croise ces informations, puis ajoute le suivi d'identité et
un raisonnement temporel.

## 2. Architecture

| Étape | Module | Entrée → sortie |
|---|---|---|
| I | `preprocessing.py` | image brute → image normalisée (CLAHE sur L, flou gaussien 3×3) |
| II | `detector.py` | image → boîtes `person` / `luggage` (YOLOv8, seuils séparés 0,35 / 0,25) |
| III | `mog2_detector.py` | image → masque statique + blobs |
| IV | `fusion.py` | pistes bagages + masque → bagages statiques confirmés |
| V | `tracker.py`, `association.py` | détections → pistes à identifiant persistant, propriétaire de chaque bagage |
| VI | `abandoned_fsm.py` | distance, durée → état et événements |
| VII | `multimedia_ui.py`, `app.py` | rendu, journal, clip preuve, floutage, son |

## 3. Méthodes

### 3.1 Dual-MOG2 et taux d'apprentissage
Dans MOG2, une nouvelle composante gaussienne rejoint le fond quand le poids cumulé de
l'ancien fond, `(1-α)^N`, passe sous `backgroundRatio` (0,9). Pour une absorption en
`N = T·fps` images on fixe donc **α = −ln(0,9) / (T·fps)**. Nous réglons
`T_lent = 600 s` et `T_rapide = 1,5 s`. Le masque candidat `FG_lent ∧ ¬FG_rapide`
alimente une carte d'évidence (+1 / −2 par image, saturée) ; un pixel est statique
après `static_confirm_s = 3 s` d'évidence. Ombres (valeur 127) = fond. Les pixels
sous une personne détectée n'accumulent pas d'évidence. Ouverture 3×3 puis fermeture
9×9, composantes connexes filtrées par l'aire (et rejet des blobs > 15 % de l'image,
typiques d'un changement global d'éclairage).

### 3.2 Fusion spatio-sémantique
Un bagage suivi est déclaré **immobile** si son centre reste dans un rayon
`max(6 px, 12 % de sa diagonale)` pendant 2 s, et **confirmé** si au moins 25 % de sa
boîte est couverte par le masque statique. Un bagage confirmé masqué par la foule
reste en mémoire tant que le masque le couvre encore ; un changement d'identifiant
du tracker est rattrapé par recouvrement (IoU > 0,3).

### 3.3 Suivi et association
DeepSORT (filtre de Kalman, association hongroise, embeddings MobileNet) avec deux
instances séparées (personnes / bagages) pour interdire tout échange d'identité entre
classes. Le **propriétaire** est le dernier porteur du bagage (chevauchement > 30 %
pendant qu'il bouge) ou, à défaut, la personne la plus proche en moyenne dans les 3 s
précédant le dépôt (rayon 1,5 m).

### 3.4 Distance corrigée de la perspective
* Homographie image → sol estimée sur ≥ 4 repères (`tools/calibrate.py`, RANSAC).
* Sans calibration : régression robuste `h(y) = a·y + b` de la hauteur apparente des
  personnes en fonction de l'ordonnée de leurs pieds ; échelle locale `h(y)/1,70 m`,
  avec un facteur de compression verticale pour l'axe de profondeur.

### 3.5 Automate et hystérésis
Seuils PETS 2006 : 2 m / 3 m / 30 s (paramétrables). La zone 2–3 m ne démarre ni
n'arrête le compte à rebours ; la remise à zéro exige 0,5 s sous 2 m ; un propriétaire
invisible depuis plus de 1,5 s est considéré éloigné. Extensions : état *Récupéré* et
alerte *Retiré par un tiers* quand une autre personne emporte le bagage.

## 4. Module multimédia
Cadres colorés par état, ligne propriétaire–bagage avec distance, anneau de compte à
rebours, zones de 2 m / 3 m projetées au sol, bandeau d'alerte clignotant, HUD (FPS,
compteurs, mode de mesure), mini-carte vue de dessus (si homographie). À chaque alerte :
capture JPEG, clip MP4 (10 s avant + 5 s après, via tampon circulaire), entrée JSONL/CSV,
sirène. Le tableau de bord Streamlit permet de régler les seuils et le floutage en direct.

## 5. Conformité (loi 09-08 / CNDP)
Pixellisation irréversible du visage (ou du corps) des passants non impliqués,
appliquée avant l'affichage **et** avant l'enregistrement des preuves ; seules les
personnes liées à un bagage restent visibles. Le système reste une aide à la décision.

## 6. Résultats

### 6.1 Scène synthétique (validation de la logique)
`tools/make_synthetic_video.py` produit une gare en perspective réelle (caméra sténopé,
hauteur 3,5 m), 60 s à 25 FPS, avec ombres portées, variation d'éclairage ±4 % et bruit
capteur. Scénarios : abandon (A), propriétaire qui reste à côté (B), propriétaire qui
s'éloigne puis revient avant 30 s (C), passant qui occulte la valise (D), vol (F).
Détections issues de la vérité terrain avec 5 % de détections manquées et un bruit de
1,5 px (détecteur *mock*), tracker de repli.

| Configuration | Abandon VP / FN / FP | Erreur temporelle | Vol VP / FN / FP | MOTA | FPS (CPU) |
|---|---|---|---|---|---|
| Homographie | 1 / 0 / 0 | 0,04 s | 1 / 0 / 0 | 0,99 | 18–34 |
| Taille apparente (sans calibration) | 1 / 0 / 0 | 0,80 s | 1 / 0 / 0 | 0,99 | 18–34 |
| Sans Dual-MOG2 (ablation) | 1 / 0 / 0 | 0,04 s | 1 / 0 / 0 | 0,99 | 28 |

*FPS mesurés sur CPU, hors YOLO, variables selon la charge de la machine ; résultats
bruts dans `docs/resultats_*.json`.*

Le scénario C (retour à 16 s) ne déclenche pas d'alerte et le scénario B reste
« surveillé » : l'hystérésis fonctionne. **Limite** : avec un détecteur parfait, Dual-MOG2
n'apporte rien (pas de fausse détection à filtrer) ; son intérêt doit être mesuré avec
YOLO réel sur ABODA / PETS (tableau 6.3).

### 6.2 Détection (YOLOv8) — à compléter après fine-tuning
| Modèle | mAP@50 | AP50 backpack | AP50 handbag | AP50 suitcase |
|---|---|---|---|---|
| YOLOv8s COCO | | | | |
| YOLOv8s fine-tuné NewLuggageDataset | | | | |

### 6.3 Événements sur benchmarks réels — à compléter
| Séquence | VP | FN | FP | Erreur temporelle | FPS |
|---|---|---|---|---|---|
| PETS 2006 S1…S7 | | | | | |
| ABODA 1…11 | | | | | |
| ABODA (ablation sans Dual-MOG2) | | | | | |

### 6.4 Suivi — à compléter
| Tracker | MOTA | IDF1 | FPS |
|---|---|---|---|
| DeepSORT | | | |
| Repli IoU + histogramme | | | |

## 7. Limites et perspectives
* Foule dense et occlusions longues : un propriétaire ré-identifié sous un nouvel
  identifiant est considéré comme éloigné (risque de fausse alerte) → Re-ID plus forte
  (OSNet / BoxMOT).
* Scènes nocturnes : CLAHE aide, mais MOG2 reste sensible au bruit → entraîner sur les
  séquences de nuit d'ABODA, réduire `var_threshold`.
* Personnes assises : leur hauteur apparente fausse l'échelle automatique → filtrage
  par ratio hauteur/largeur déjà en place, homographie recommandée en production.
