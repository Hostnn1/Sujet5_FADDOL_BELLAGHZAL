"""Préparer les poids dlib et, sur demande, les seules images de démonstration."""
import argparse
import bz2
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import urllib.request
import zipfile
from contextlib import closing

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SEUIL = ROOT/'reports/phase3/seuil_fixe.json'
SHA = '400ede42ae78eac76341e5d32011f746430abd401c8c8156f6486ce2b1368d55'
URL = 'https://github.com/davisking/dlib-models/raw/master/'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def modeles(source=None):
    raw = SEUIL.read_bytes()
    if digest(raw) != SHA:
        raise ValueError('Seuil modifié')
    for name, reference in json.loads(raw)['models_sha256'].items():
        path = ROOT/'models'/name
        path.parent.mkdir(exist_ok=True)
        if path.exists():
            data = path.read_bytes()
        elif source:
            local = source/name
            data = local.read_bytes() if local.is_file() else bz2.decompress((source/(name+'.bz2')).read_bytes())
        else:
            with urllib.request.urlopen(URL+name+'.bz2', timeout=120) as response:
                data = bz2.decompress(response.read())
        if digest(data) != reference:
            raise ValueError(f'Poids différents pour {name}. Aucun remplacement.')
        if not path.exists():
            with path.open('xb') as f:
                f.write(data)
        print('Modèle vérifié', name)


def exemples(archive):
    import numpy as np
    from src import verification as vf
    from app import science
    folder = science.DEMO
    if folder.exists():
        if not science.disponible():
            raise ValueError('Dossier data/demo incomplet. Le conserver séparément avant de reprendre.')
        for idx in science.DEMOS:
            row, _ = science.demo(idx)
            science.cached_vectors(row)
        print('Cache de démonstration déjà prêt.')
        return
    # Chercher par contenu pour tolérer un changement du dossier racine du ZIP.
    known = json.loads(science.checked('demo.json').read_bytes())
    names = {item['sha256']: name for name, item in known.items()}
    crcs = {item['crc'] for item in known.values()}
    photos = {}
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            if info.CRC in crcs and 0 < info.file_size <= 8*1024**2:
                data = z.read(info)
                key = names.get(digest(data))
                if key:
                    photos[key] = data
    if set(photos) != set(known):
        raise ValueError('Les 12 portraits exacts sont requis. Vérifier la variante LFW Deep Funneled.')
    with science.checked('predictions.csv').open(encoding='utf-8') as f:
        rows = {int(r['id']): r for r in csv.DictReader(f)}
    threshold = vf.locked()['threshold']
    folder.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as zone:
        tmp = Path(zone)/'demo'
        tmp.mkdir()
        cache = tmp/'lfw.sqlite'
        with closing(sqlite3.connect(cache)) as db, db:
            db.execute('CREATE TABLE portraits(image TEXT PRIMARY KEY, status TEXT, embedding BLOB)')
            for idx in science.DEMOS:
                row = rows[idx]
                pair = []
                for side in 'ab':
                    name = f'{idx}{side}.jpg'
                    data = photos[name]
                    (tmp/name).write_bytes(data)
                    timings = dict.fromkeys(('lecture_rgb','detection','alignement','extraction'), 0)
                    state, vec = vf.extract(data, timings)
                    if state != row['status_'+side]:
                        raise RuntimeError(f'Détection non concordante, paire {idx}')
                    pair.append(vec)
                    db.execute('INSERT INTO portraits VALUES (?,?,?)',
                               (name, state, None if vec is None else vec.tobytes()))
                dist = vf.cosine(*pair) if all(x is not None for x in pair) else None
                if vf.decision(dist, threshold) != row['decision']:
                    raise RuntimeError(f'Décision différente, paire {idx}')
                if dist is not None:
                    np.testing.assert_allclose(dist, float(row['distance']), rtol=0, atol=1e-5)
        (tmp/'cache.sha256').write_text(digest(cache.read_bytes()), encoding='ascii')
        tmp.rename(folder)
    print('Six démonstrations vérifiées et préparées en local. Ne pas diffuser data/.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modeles', type=Path, help='Répertoire local des poids .dat ou .dat.bz2')
    parser.add_argument('--lfw', type=Path, help='Archive externe LFW Deep Funneled')
    args = parser.parse_args()
    modeles(args.modeles)
    if args.lfw:
        exemples(args.lfw)
