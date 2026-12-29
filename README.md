# FaceVerify – Vérification faciale automatique par Deep Learning

**Étude, calibration et évaluation reproductible sur LFW Deep Funneled avec application locale Streamlit**

Walid Faddol et Imane Bellghzal · Encadrement par Pr. Houda Orchi  
EMSI Casablanca · 5ᵉ année ingénieur IA & Data · Vision Artificielle · Sujet 5 · 2026-2027

## Lire les travaux

Le [rapport officiel de 51 pages](01_Rapport/rapport.pdf) et le [notebook exécuté](02_Notebook/FaceVerify_Walid_Faddol_Imane_Bellghzal.ipynb) contiennent les résultats. Les sorties du notebook sont enregistrées. Leur consultation dans Jupyter ne nécessite ni téléchargement de LFW ni recalibration.

Comment savoir si deux portraits représentent la même personne quand un visage peut être absent ou ambigu ? FaceVerify isole un portrait unique sur chaque image, puis accepte la paire si sa distance cosinus est inférieure ou égale à **0.09066983476042456**. Sans deux représentations valides, la comparaison reste impossible.

Le détecteur HOG de dlib, les cinq repères et le recadrage 150 × 150 alimentent un ResNet préentraîné sur CPU. L’apprentissage concerne le seuil sur DevTrain. Le calcul utilise Python 3.11, OpenCV, dlib, NumPy, pandas, SciPy, scikit-learn et SQLite. Matplotlib et Seaborn servent à l’analyse graphique.

## Lire les performances sur LFW DevTest

| Indicateur | Mesure | Population |
|---|---:|---|
| Couverture | 91,00 % | 910 décisions sur 1 000 demandes |
| Exactitude conditionnelle | 98,9011 % | 900 décisions correctes sur 910 |
| Réussite globale | 90,00 % | 900 bonnes réponses sur 1 000 |
| Exactitude équilibrée | 98,8876 % | 442 positives et 468 négatives exploitables |
| FAR / FRR | 0,6410 % / 1,5837 % | 3 fausses acceptations et 7 faux rejets |
| ROC-AUC | 0,999057 | Scores des paires exploitables |
| Temps moyen sans cache | 14,545 ms | Deux portraits sur le Mac de référence, modèles chargés |

## Parcourir et exécuter le projet

| Chemin | Contenu |
|---|---|
| `01_Rapport/` et `02_Notebook/` | Rapport et étude Jupyter |
| `app/` et `.streamlit/` | Interface, ressources visuelles et configuration locale |
| `src/` | Prétraitement, calibration, inférence, évaluation et figures |
| `reports/` | Audit agrégé, [seuil gelé](reports/phase3/seuil_fixe.json), [mesures DevTest](reports/phase4/metrics.json) et graphiques |
| `scripts/` et `tests/` | Préparation des ressources, reproduction et contrôles |
| `05_Documentation/` | Installation, sources, conditions d’utilisation et procédure LFW |
| `models/` | Deux poids dlib inclus dans la version complète, téléchargeables dans la version légère |

Extraire l’archive, ouvrir un terminal à la racine et suivre [Installation.md](05_Documentation/Installation.md) pour créer et activer `.venv311`. Depuis cet environnement, exécuter les commandes suivantes selon le besoin.

```sh
python -m pip install -r requirements.txt
python scripts/preparer.py
python -m notebook 02_Notebook/FaceVerify_Walid_Faddol_Imane_Bellghzal.ipynb
```

Dans un second terminal avec le même environnement, lancer `python -m streamlit run app/main.py --server.address=127.0.0.1 --server.port=8501` puis ouvrir [FaceVerify](http://127.0.0.1:8501). Les lanceurs `FaceVerify.command` et `FaceVerify.bat` offrent un accès direct.

Les photos personnelles sont traitées en mémoire. Les six exemples nécessitent [LFW Deep Funneled](05_Documentation/Dataset.md) et la commande `python scripts/preparer.py --lfw archive.zip`. Les modèles proviennent du [dépôt de Davis King](https://github.com/davisking/dlib-models). Le corpus et les vecteurs biométriques individuels ne sont pas distribués sous forme de fichiers.

Les portraits LFW sont préalignés. Les exclusions peuvent favoriser les cas faciles. L’évaluation ne mesure ni les performances sur de véritables couples carte–selfie, ni la vivacité, ni l’authenticité du document. Une distance n’est pas une probabilité individuelle.
