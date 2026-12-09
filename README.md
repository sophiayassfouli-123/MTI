# 🧳 Détection des bagages abandonnés dans une gare ou un aéroport

**Projet Multimédia et Traitement d'Image — Sujet n° 11 — ENSA Kénitra**
Rania Srir · Sophia Yassfouli · Bouchra Wissam · Meryem Benameur

Prototype d'analyse vidéo qui repère un bagage laissé sans surveillance : un objet
immobile dont le propriétaire s'est éloigné **au-delà de 3 m pendant plus de 30 s**
(règle PETS 2006). Le système combine traitement d'image classique et Deep Learning :

| Brique | Technique | Rôle |
|---|---|---|
| Prétraitement | CLAHE (LAB) + débruitage | stabilité face à l'éclairage et aux ombres |
| Détection sémantique | **YOLOv8** (fine-tuné) | personnes, sacs à dos, sacs à main, valises |
| Objets immobiles | **Dual-MOG2** + évidence temporelle + morphologie | pixels devenus statiques |
| Fusion | Dual-MOG2 ∩ YOLO | élimine ombres, reflets, décor fixe |
| Suivi | **DeepSORT** (Re-ID) | identifiants persistants malgré les occlusions |
| Association | porteur + proximité au moment du dépôt | lien propriétaire ↔ bagage |
| Distance | homographie **ou** taille apparente des personnes | mètres corrigés de la perspective |
| Décision | automate d'états avec hystérésis | Porté → Déposé → Suspect → Abandonné → Récupéré |
| Multimédia | tableau de bord Streamlit, clip preuve, floutage | aide à la décision, loi 09-08 / CNDP |

---

## 🚀 Démarrage rapide (5 minutes, sans GPU)

```bash
pip install -r requirements.txt

# 1. Générer la scène de démonstration (gare synthétique + vérité terrain)
python tools/make_synthetic_video.py

# 2. Lancer l'analyse dans une fenêtre (détecteur « mock » = vérité terrain, pas besoin de YOLO)
python main.py --detector mock

# 3. Ou ouvrir le tableau de bord multimédia
streamlit run app.py
```

Sur une vraie vidéo (YOLOv8 est téléchargé automatiquement au premier lancement) :

```bash
python main.py --source data/ABODA/video1.avi
python main.py --source chemin/vers/PETS2006/S1-T1-C/3      # dossier d'images JPEG accepté
python main.py --source 0                                   # webcam
python main.py --source video.mp4 --blur --save --no-display
```

Touches : `espace` pause · `d` masques Dual-MOG2 · `q` quitter.

---

## 🧠 Fonctionnement

```
flux vidéo ─► prétraitement CLAHE ─┬─► YOLOv8 ──► DeepSORT ─────────┐
                                   └─► Dual-MOG2 (lent / rapide) ───┴─► fusion ─► association ─► automate ─► alertes + preuves
```

### Dual-MOG2 (`src/mog2_detector.py`)
Deux soustracteurs de fond tournent en parallèle :
* **lent** : un objet n'y entre qu'après ~10 min → il retient le décor permanent ;
* **rapide** : il absorbe un objet arrêté en ~1,5 s.

Un pixel est *statique* quand `FG_lent = 1 et FG_rapide = 0`. Le taux d'apprentissage
est calculé à partir d'un **temps d'absorption** : avec `backgroundRatio = 0,9`, l'objet
entre dans le fond quand `(1-α)^N < 0,9`, d'où `α = −ln(0,9) / N`. Une carte d'évidence
temporelle (incrément / décrément) filtre le bruit, les ombres (valeur 127) sont
traitées comme du fond et les pixels couverts par une personne ne peuvent pas
accumuler d'évidence (quelqu'un qui attend debout n'est pas un bagage).

### Distance métrique (`src/geometry.py`)
* **Homographie** : `python tools/calibrate.py --source <vidéo>` puis cliquer ≥ 4 repères au sol.
* **Automatique** (sans calibration) : en vue plongeante, la hauteur apparente d'une
  personne suit `h(y) = a·y + b`. Cette droite est apprise en ligne (moindres carrés
  robustes) et donne l'échelle locale `h(y) / 1,70 m` pixels par mètre.

### Automate d'états (`src/abandoned_fsm.py`)

| Situation | État | Affichage |
|---|---|---|
| propriétaire ≤ 2 m | Surveillé, compteur à zéro | vert |
| 2 m < d ≤ 3 m | Avertissement (le chronomètre continue s'il tourne déjà) | orange |
| d > 3 m depuis ≤ 30 s | Suspect, compte à rebours | anneau de progression |
| d > 3 m depuis > 30 s | **ALERTE ABANDON** + son + clip preuve | rouge clignotant |
| propriétaire hors champ | considéré comme éloigné (après 1,5 s de grâce) | « hors champ » |
| repris par le propriétaire | Récupéré | bleu |
| emporté par un tiers | **Retiré par un tiers** (alerte vol, option) | violet |

Hystérésis : il faut rester ≤ 2 m pendant 0,5 s pour remettre le compteur à zéro ; un
bagage qui « tremble » sans porteur ne relâche pas la vigilance.

Tous les seuils sont dans [`config.yaml`](config.yaml) et réglables en direct dans le tableau de bord.

---

## 📁 Structure

```
projet_bagage/
├── main.py                  # orchestration en ligne de commande
├── app.py                   # tableau de bord Streamlit
├── config.yaml              # tous les paramètres
├── src/
│   ├── preprocessing.py     # CLAHE + débruitage
│   ├── detector.py          # YOLOv8 (+ détecteur mock pour les tests)
│   ├── mog2_detector.py     # Dual-MOG2 + évidence + morphologie
│   ├── fusion.py            # registre des bagages, fusion MOG2 ∩ YOLO, occlusions
│   ├── tracker.py           # DeepSORT (+ repli IoU/hongrois/histogramme)
│   ├── geometry.py          # homographie / échelle par taille apparente
│   ├── association.py       # liaison propriétaire ↔ bagage
│   ├── abandoned_fsm.py     # automate d'états et seuils
│   ├── multimedia_ui.py     # rendu, floutage, clips preuves, son
│   └── pipeline.py          # assemblage de toutes les briques
├── tools/
│   ├── make_synthetic_video.py   # scène de test avec vérité terrain et homographie exacte
│   ├── evaluate.py               # VP/FN/FP, erreur temporelle, MOTA/IDF1, FPS
│   └── calibrate.py              # calibration de l'homographie au sol
├── training/
│   ├── prepare_dataset.py        # fusion NewLuggageDataset + Kaggle, classes unifiées
│   ├── train_yolo.py             # fine-tuning YOLOv8
│   ├── luggage.yaml
│   └── fine_tuning_colab.ipynb   # notebook Kaggle / Colab
├── tests/test_logic.py      # tests unitaires (automate, géométrie, Dual-MOG2)
├── docs/rapport_technique.md
├── models/                  # yolov8_luggage.pt après fine-tuning
├── data/videos_test/
└── output/{clips_preuves, logs_alertes}/
```

---

## 📊 Évaluation

```bash
python tools/evaluate.py --source data/videos_test/demo_synthetique.mp4 --detector mock
python tools/evaluate.py --source data/videos_test/demo_synthetique.mp4 --detector mock --no-mog      # ablation
python tools/evaluate.py --source data/videos_test/demo_synthetique.mp4 --detector mock --auto-scale  # sans homographie
python tools/evaluate.py --source data/ABODA/video3.avi --gt data/ABODA/video3_gt.json               # vraie vidéo
```

Format de la vérité terrain pour PETS 2006 / ABODA (instants d'alarme tirés des annotations officielles) :

```json
{"expected_alerts": [{"kind": "ABANDON", "t": 113.0}]}
```

Tests unitaires : `python -m pytest tests -q`

---

## 📦 Jeux de données

| Rôle | Jeu | Où le mettre |
|---|---|---|
| Fine-tuning | [NewLuggageDataset](https://github.com/CostiCatargiu/NewLuggageDataset) | `datasets/raw/` puis `training/prepare_dataset.py` |
| Enrichissement | Suitcase/Luggage & Handbag (DataCluster Labs, Kaggle) | `datasets/raw/` |
| Benchmark 1 | [ABODA](https://github.com/kevinlin311tw/ABODA) | `data/ABODA/` |
| Benchmark 2 | PETS 2006 (+ AVSS 2007) | `data/PETS2006/` |

Fine-tuning sur GPU : ouvrir `training/fine_tuning_colab.ipynb` sur Kaggle ou Colab, ou
`python training/train_yolo.py --epochs 80 --imgsz 960`. Le modèle obtenu est copié dans
`models/yolov8_luggage.pt` et utilisé automatiquement (repli sur `yolov8s.pt` COCO sinon).

---

## ⚖️ Cadre légal et limites

* Aide à la décision uniquement : l'agent de sécurité reste décisionnaire après vérification visuelle.
* Les images de personnes sont des données personnelles (loi 09-08, CNDP) : l'option
  `--blur` / `privacy_blur` pixellise les passants non impliqués (propriétaires et porteurs
  restent visibles pour la preuve), y compris dans les clips enregistrés.
* Cas difficiles : foule très dense, occlusions prolongées, ombres marquées, scènes nocturnes.
