# Données, modèles et reproduction

## Ressources externes

L’étude porte sur **Labeled Faces in the Wild**, Université du Massachusetts à Amherst, variante **Deep Funneled**. Le [rapport de Huang et coll.](https://people.cs.umass.edu/~elm/papers/lfw.pdf) décrit le corpus et [Learning to Align from Scratch](https://proceedings.neurips.cc/paper/2012/hash/d81f9c1be2e08964bf9f24b15f0e4900-Abstract.html) décrit l’alignement. La bibliographie complète figure à la fin du rapport.

Depuis la [fiche Kaggle LFW](https://www.kaggle.com/datasets/jessicali9530/lfw-dataset), télécharger manuellement la variante qui contient `lfw-deepfunneled/lfw-deepfunneled/` et les CSV `matchpairsDevTrain.csv`, `mismatchpairsDevTrain.csv` et leurs équivalents DevTest. Une connexion Kaggle peut être requise. Respecter les conditions d’accès et les droits associés aux photographies. La copie du projet comptait 13 233 JPEG et dix CSV. Conserver le ZIP dans un emplacement privé. Les commandes ci-dessous supposent qu’il s’appelle `archive.zip` dans le répertoire courant.

La copie de référence porte l’empreinte SHA-256 `fff0f15b1f848f0d834f8df58ca2e3273bda21e37bd9a895acf66de60521ba10`. Une remise en paquet par le fournisseur peut modifier l’empreinte du conteneur. La disponibilité exacte de ce binaire n’est pas garantie.

## Démonstrations

Une fois [l’environnement activé](Installation.md), lancer depuis la racine du rendu les deux commandes suivantes.

```sh
python scripts/preparer.py --lfw archive.zip
python tests/test_faceverify.py
```

Le premier script vérifie les modèles puis retrouve les douze JPEG au moyen de leurs empreintes, sans extraire les autres portraits. Il prépare un cache SQLite local pour les paires 1, 501, 684, 60, 11 et 131. Il vérifie les statuts, les décisions et, le cas échéant, les distances de référence avec une tolérance absolue de 10⁻⁵ adaptée aux différences de calcul entre plateformes. Le seuil reste exact. Toute divergence de décision bloque la préparation.

Le cache de démonstration possède sa propre empreinte locale. Cette empreinte détecte une modification ultérieure du fichier. Elle ne remplace pas l’empreinte historique du cache scientifique. Lors d’une démonstration, HOG et les repères sont réévalués sur les images. Les vecteurs sont lus en mode SQLite lecture seule, puis la décision est recalculée. Aucune photographie personnelle n’alimente cette base.

## Reproduction facultative depuis le corpus complet

La reproduction au niveau des images exige le ZIP exact. Elle conserve les données privées dans `data/`. Le premier appel extrait et contrôle les membres de la copie validée puis exécute le pilote de 20 images. Le second contrôle le catalogue et les deux vues. Le troisième reprend l’extraction des portraits manquants par lots de 20, vérifie les distances archivées puis évalue à seuil constant.

```sh
python scripts/reproduire.py archive.zip
python scripts/audit_lfw.py
python scripts/reproduire.py archive.zip --complet
```

L’option supplémentaire `--chronometrer` mesure des temps propres à la machine. Les sorties locales vont dans `data/reproduction/` et le cache dans `data/cache/`. Utiliser la même version de Python, des bibliothèques et des poids en cas de reprise. Les temps historiques du tableau de bord restent intacts.

## Périmètre de diffusion et sources

Les chemins individuels ont été retirés des tableaux distribués. Les identifiants de blocs suffisent à reproduire les intervalles de confiance. Le filtrage de `reports/phase4/predictions.csv` sur `outcome` retrouve les dix erreurs (FP, FN) et les 90 abstentions (INCONCLUSIVE). Les figures du notebook privilégient les agrégats. Le rapport officiel conserve ses propres illustrations et les attributions académiques.

Le code et les résultats sont destinés à la consultation universitaire. Ne pas transmettre le dossier `data/` créé localement, les portraits, les vecteurs ni le ZIP du corpus avec ce rendu.

Les deux modèles dlib sont de Davis E. King. Le [dépôt dlib-models](https://github.com/davisking/dlib-models) publie ces fichiers sous [CC0 1.0](https://github.com/davisking/dlib-models/blob/master/LICENSE). Les droits relatifs aux autres logiciels et aux photographies restent distincts. Les versions, les paramètres et les deux empreintes des modèles sont enregistrés dans [seuil_fixe.json](../reports/phase3/seuil_fixe.json).
