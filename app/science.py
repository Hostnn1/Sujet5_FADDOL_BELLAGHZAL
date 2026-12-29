"""Lectures contrôlées des artefacts scientifiques. Pas de réécriture des résultats."""
import csv
import json
import sqlite3
from contextlib import closing

import numpy as np
from src import verification as vf, vision as v

P4 = v.ROOT/'reports/phase4'
DEMOS = {1:'Même personne',501:'Identités différentes',684:'Faux positif',
         60:'Faux négatif',11:'Plusieurs visages',131:'Sans détection'}
CHARTS = {
    'Matrice de confusion':('01_matrice','Les lignes donnent la vérité terrain. Les 90 demandes impossibles restent hors de cette matrice.'),
    'Matrice normalisée':('02_normalisee','Chaque ligne totalise 100 %. Les faux rejets sont plus fréquents que les fausses acceptations.'),
    'Courbe ROC':('03_roc','Le point orange montre la décision au seuil gelé. La courbe décrit le classement des scores.'),
    'Précision et rappel':('04_precision_rappel','La précision dépend de la proportion de paires positives dans le jeu étudié.'),
    'Distances cosinus':('05_distances','À gauche du seuil, égalité comprise, la paire est acceptée. Un recouvrement subsiste.'),
    'DevTrain et DevTest':('06_comparaison','La baisse de précision équilibrée est de 0,32 point entre calibration et test.'),
    'FAR et FRR':('07_far_frr','La borne supérieure de l’intervalle du FAR dépasse 1 %. Le taux observé ne constitue pas une garantie.'),
    'Décisions et exclusions':('10_decisions','Les exclusions touchent 58 paires positives et 32 paires négatives.'),
}


def checked(rel):
    path=P4/rel
    hashes={name:h for h,name in (line.split('  ',1) for line in (P4/'resultats.sha256').read_text(encoding='utf-8').splitlines())}
    if v.digest(path)!=hashes[path.relative_to(v.ROOT).as_posix()]:
        raise RuntimeError("Fichier de résultats modifié")
    return path


def results():
    cfg=vf.locked()
    r=json.loads(checked('metrics.json').read_text(encoding='utf-8'))
    if r['threshold_sha256']!=vf.SHA or cfg['threshold']!=r['threshold'] or r['method']!=cfg['method']:
        raise RuntimeError("Configuration incohérente")
    with checked('benchmark_cpu.csv').open() as f:
        r['cpu']={row['operation']:row for row in csv.DictReader(f)}
    return r


# Les six paires sont préparées sur le poste destinataire, sans exporter le cache de recherche.
DEMO = v.ROOT / 'data' / 'demo'
CACHE = DEMO / 'lfw.sqlite'


def disponible():
    return CACHE.is_file() and (DEMO/'cache.sha256').is_file()


def empreinte_cache():
    return (DEMO/'cache.sha256').read_text(encoding='ascii').strip()


def demo(idx):
    if idx not in DEMOS:
        raise ValueError('Exemple inconnu')
    with checked('predictions.csv').open(encoding='utf-8') as f:
        row = next(r for r in csv.DictReader(f) if int(r['id']) == idx)
    inventaire = json.loads(checked('demo.json').read_bytes())
    photos = []
    for side in 'ab':
        key = f'{idx}{side}.jpg'
        row[side] = key
        if v.digest(DEMO/key) != inventaire[key]['sha256']:
            raise RuntimeError('Portrait modifié')
        photos.append((DEMO/key).read_bytes())
    return row, photos


def cached_vectors(row):
    if v.digest(CACHE) != empreinte_cache():
        raise RuntimeError('Cache de démonstration modifié')
    vectors = []
    with closing(sqlite3.connect(CACHE.as_uri()+'?mode=ro', uri=True)) as db:
        for side in 'ab':
            status, blob = db.execute('SELECT status,embedding FROM portraits WHERE image=?',
                                      (row[side],)).fetchone()
            if status != row['status_'+side]:
                raise RuntimeError('Statut incohérent')
            vectors.append(np.frombuffer(blob, '<f4') if blob else None)
    return vectors
