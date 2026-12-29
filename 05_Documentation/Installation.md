# Installation et lancement

Décompresser tout le dossier puis ouvrir un terminal dans le répertoire qui contient `requirements.txt`. L’application utilise ses chemins relatifs et la configuration `.streamlit/config.toml`. Conserver les noms de dossiers. Utiliser Python 3.11 64 bits.

## 1. Préparer l’environnement

Sur macOS, si dlib doit être compilé, disposer des outils en ligne de commande Xcode. La commande `xcode-select --install` les propose si nécessaire. Créer ensuite un environnement local.

```sh
python3.11 -m venv .venv311
source .venv311/bin/activate
```

Sous Windows, utiliser l’invite de commandes (cmd.exe) avec Python 3.11 et, pour compiler dlib, les outils Visual Studio Build Tools comprenant le développement C++ pour ordinateur de bureau et le SDK Windows.

```bat
py -3.11 -m venv .venv311
.venv311\Scripts\activate.bat
```

Dans le terminal activé, préparer CMake avant dlib. Les versions sont celles de l’environnement de référence sur Mac ARM64. La disponibilité de binaires et du compilateur dépend de la plateforme.

```sh
python -m pip install cmake==3.31.10
python -m pip install -r requirements.txt
python -m pip check
python -m ipykernel install --sys-prefix --name faceverify311 --display-name "FaceVerify (Python 3.11)"
```

## 2. Contrôler les modèles

```sh
python scripts/preparer.py
```

Le script contrôle le seuil et chaque fichier de poids. Pour les modèles manquants, il télécharge les archives BZip2 du [dépôt officiel](https://github.com/davisking/dlib-models), les décompresse en mémoire et vérifie le SHA-256 avant écriture. Il refuse de remplacer un poids différent. La version complète contient les deux fichiers et fonctionne hors ligne après installation des dépendances.

En cas de réseau restreint, placer les deux fichiers `.dat` ou `.dat.bz2` téléchargés séparément dans `poids`, puis utiliser `python scripts/preparer.py --modeles poids`. Les noms attendus sont `shape_predictor_5_face_landmarks.dat` et `dlib_face_recognition_resnet_model_v1.dat`.

## 3. Ouvrir le notebook et l’application

```sh
python -m notebook 02_Notebook/FaceVerify_Walid_Faddol_Imane_Bellghzal.ipynb
```

Choisir le noyau FaceVerify dans Jupyter. Les sorties de référence sont présentes. Pour vérifier les résultats dans un noyau neuf, exécuter toutes les cellules dans l’ordre. La partie statistique fonctionne sans LFW ni poids téléchargés. La dernière cellule de code confirme les six cas sur images si les [exemples locaux](Dataset.md) sont préparés. Sans eux, elle indique la procédure. Le notebook ne modifie jamais le seuil.

Sur macOS, lancer `bash FaceVerify.command`. Sous Windows, double-cliquer sur `FaceVerify.bat`. La commande portable équivalente est la suivante.

```sh
python -m streamlit run app/main.py --server.address=127.0.0.1 --server.port=8501
```

Ouvrir [127.0.0.1:8501](http://127.0.0.1:8501). Pour importer des photos, préparer les poids. Pour utiliser les boutons d’exemples, préparer aussi LFW. Après usage, réinitialiser la session puis arrêter le serveur par Ctrl+C.

## 4. Valider l’installation

La commande `python scripts/verifier.py` contrôle les fichiers distribués sans ressource externe. Après préparation des modèles et des six exemples, lancer `python tests/test_faceverify.py`. Les onze tests utilisent AppTest, dont une capture injectée en mémoire. Le contrôle de la caméra physique relève du navigateur.

Les fichiers `reports/phase3/resultats.sha256` et `reports/phase4/resultats.sha256` décrivent les livrables distribués. Le chemin du notebook, les manifestes et le cache indiqués en annexe B du rapport décrivent le poste expérimental. La version portable garde la structure `app/`, `src/` et `reports/` pour préserver les imports. Ses manifestes couvrent les CSV sans chemins nominatifs et les figures effectivement incluses. L’empreinte historique du cache complet reste dans le JSON à titre de traçabilité.
