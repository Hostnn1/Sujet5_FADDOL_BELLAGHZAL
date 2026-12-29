# FaceVerify — Vérification d’identité par comparaison de visages

**Walid Faddol** · EMSI Casablanca · 5ᵉ année IA & Data  
Vision par Ordinateur & Audio · 2026–2027

FaceVerify compare deux photos et détermine si elles représentent la même personne. Le projet utilise le jeu de données LFW Deep Funneled, composé de 13 233 portraits répartis entre 5 749 personnes. Les visages sont détectés avec le détecteur HOG de dlib, alignés à partir de cinq points, puis représentés par des vecteurs de 128 dimensions calculés par le réseau ResNet de dlib.

Deux portraits sont considérés comme appartenant à la même personne lorsque la distance cosinus entre leurs vecteurs est inférieure ou égale à **0,09067**. Ce seuil a été choisi sur DevTrain et appliqué sans modification sur DevTest.

## Structure du projet

~~~text
IdentityVerification/
├── app/                 Application Streamlit et éléments de l’interface
├── src/                 Traitement des visages, calibration, évaluation et graphiques
├── scripts/             Extraction des données, calcul des vecteurs et benchmark
├── notebooks/           Notebook d’analyse et d’expériences 01_LFW.ipynb
├── models/              Modèles préentraînés dlib
├── data/                Données LFW et vecteurs enregistrés
├── reports/             Résultats et figures
├── deliverables/        Rapport et présentation
├── archive.zip          Archive initiale des données
├── FaceVerify.command   Lanceur de l’application pour macOS
└── requirements.txt     Dépendances Python
~~~

Dans `reports/`, les dossiers `phase2`, `phase3` et `phase4` correspondent respectivement à l’extraction des vecteurs, à la calibration du seuil et à l’évaluation finale.

## Installation

Le projet a été développé avec Python 3.11. Sur macOS ou Linux :

~~~bash
python3.11 -m venv .venv311
source .venv311/bin/activate
pip install -r requirements.txt
~~~

Sur Windows (PowerShell) :

~~~powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\Activate.ps1
pip install -r requirements.txt
~~~

Les données sont à placer dans `data/raw/`. Pour les extraire depuis `archive.zip` :

~~~bash
python scripts/extract.py
~~~

Le dossier `models/` doit contenir les deux fichiers du [dépôt dlib-models](https://github.com/davisking/dlib-models), une fois décompressés :

- `shape_predictor_5_face_landmarks.dat`
- `dlib_face_recognition_resnet_model_v1.dat`

## Lancement

Depuis la racine du projet, avec l’environnement virtuel activé :

~~~bash
streamlit run app/main.py
~~~

Ouvrir ensuite [http://127.0.0.1:8501](http://127.0.0.1:8501). Sur macOS, il est aussi possible de lancer `./FaceVerify.command`.

L’application comporte quatre pages : l’accueil, la comparaison de deux photos, les performances sur DevTest et la méthodologie. Les photos importées doivent être au format JPEG ou PNG.

Pour consulter le notebook :

~~~bash
python -m notebook notebooks/01_LFW.ipynb
~~~

## Extraction des vecteurs

Les vecteurs déjà calculés sont enregistrés dans `data/cache/lfw.sqlite`. Les commandes suivantes permettent de calculer les vecteurs manquants puis de produire le bilan :

~~~bash
python scripts/phase2.py --pilot
python scripts/phase2.py
python scripts/synthese.py
~~~

Le script de benchmark `scripts/benchmark4.py` relance les mesures de temps et remplace les mesures enregistrées.

## Résultats

L’extraction a fourni un vecteur pour 4 768 images sur 4 992 (95,51 %). Les autres images ne contenaient aucun visage détecté ou en contenaient plusieurs.

| Indicateur | DevTrain | DevTest |
|---|---:|---:|
| Paires exploitables | 2 013 / 2 200 | 910 / 1 000 |
| Accuracy | 99,21 % | 98,90 % |
| Balanced Accuracy | 99,21 % | 98,89 % |
| Précision | 99,30 % | 99,32 % |
| Rappel | 99,11 % | 98,42 % |
| FAR | 0,70 % | 0,64 % |
| FRR | 0,89 % | 1,58 % |
| ROC-AUC | 0,999649 | 0,999057 |

Sur les 1 000 paires de DevTest, 900 décisions sont correctes, 10 sont erronées (3 fausses acceptations et 7 faux rejets) et 90 paires n’ont pas pu être comparées. Une comparaison prend en moyenne 14,545 ms sans cache et 0,103 ms avec les vecteurs enregistrés, sur le Mac ARM64 utilisé pour les mesures.

## Limites

Les images LFW sont des portraits déjà alignés, et non des photos de cartes d’identité ou des selfies. Ce prototype ne vérifie ni l’authenticité d’un document ni la présence physique de l’utilisateur. Les portraits, les vecteurs et les figures contenant des visages sont à conserver en local.
