"""Extraction séquentielle, transactions de 20 portraits et reprise automatique."""
from pathlib import Path
import csv
import json
import sqlite3
import sys
import time
import platform
import hashlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import vision as v
import numpy as np


def verify_rows(rows):
    for name,status,n,up,seconds,blob in rows:
        assert seconds > 0 and up in (0,1)
        if status == 'ok':
            a = np.frombuffer(blob, '<f4')
            assert n == 1 and a.shape == (128,) and np.isfinite(a).all() and a.any(), name
        else:
            assert blob is None and ((status == 'multiple' and n>1) or
                                     (status in ('absent','illisible') and n==0)), name


def main():
    assert Path(sys.prefix) == v.ROOT/'.venv311'
    groups, pairs = v.protocols()
    split = {k:d for d,keys in groups.items() for k in keys}
    print({d:len(keys) for d,keys in groups.items()}, len(split))
    v.OUT.mkdir(parents=True, exist_ok=True)
    v.CACHE.parent.mkdir(parents=True, exist_ok=True)
    # Éviter toute reprise sur des données, poids ou réglages différents.
    expected = json.loads((v.ROOT/'reports/phase3/seuil_fixe.json').read_text())['models_sha256']
    hashes = {p.name:v.digest(p) for p in v.MODELS}
    assert hashes == expected
    with (v.ROOT/'reports/inventaire.csv').open() as f:
        inventory = {r['image']:r['octets'] for r in csv.DictReader(f)}
    for k in split:
        if v.digest(v.BASE/k) != inventory[k]:
            raise ValueError(f'Image modifiée : {k}')
    manifest = dict(models=hashes, source=v.digest(Path(v.__file__)), python=platform.python_version(),
                    dlib=v.dlib.__version__, opencv=v.cv2.__version__, numpy=np.__version__,
                    inputs=hashlib.sha256(json.dumps([(k,split[k],inventory[k]) for k in split]).encode()).hexdigest())
    db = sqlite3.connect(v.CACHE)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS portraits(image TEXT PRIMARY KEY, status TEXT, faces INTEGER,
            up INTEGER, seconds REAL, embedding BLOB);
        CREATE TABLE IF NOT EXISTS batches(n INTEGER, seconds REAL);
        CREATE TABLE IF NOT EXISTS config(manifest TEXT);
    """)
    saved = db.execute('SELECT manifest FROM config').fetchone()
    if saved and json.loads(saved[0]) != manifest:
        raise RuntimeError('Cache incompatible. Archiver le fichier avant un nouveau calcul.')
    if not saved:
        with db:
            db.execute('INSERT INTO config VALUES (?)',(json.dumps(manifest),))
    assert db.execute("PRAGMA integrity_check").fetchone()[0] == 'ok'
    verify_rows(db.execute("SELECT * FROM portraits"))
    done = {r[0] for r in db.execute("SELECT image FROM portraits")}
    assert done <= split.keys()
    print('Déjà enregistrées',len(done))
    if len(done)<len(split):
        v.load()
    sample = v.pilot(groups)
    def process(keys):
        # La durée du lot comprend les insertions, hors validation du commit.
        for i in range(0, len(keys), 20):
            start = time.perf_counter()
            batch = [v.describe(k) for k in keys[i:i+20]]
            verify_rows(batch)
            with db:
                db.executemany("INSERT INTO portraits VALUES (?,?,?,?,?,?)",batch)
                db.execute("INSERT INTO batches VALUES (?,?)",(len(batch),time.perf_counter()-start))
            if i%500 == 0:
                print(i+len(batch), '/',len(keys), flush=True)
    process([k for k in sample if k not in done])
    state = dict(db.execute('SELECT image,status FROM portraits'))
    assert any(state[k]=='ok' for k in sample)
    print('Pilote',sum(state[k]=='ok' for k in sample),'sur 20')
    if '--pilot' in sys.argv:
        return
    process([k for k in split if k not in state])
    rows = db.execute("SELECT * FROM portraits ORDER BY image").fetchall()
    verify_rows(rows)
    assert {r[0] for r in rows} == split.keys()
    n, total = db.execute('SELECT SUM(n),SUM(seconds) FROM batches').fetchone()
    assert n==len(rows)
    db.close()
    with (v.OUT/'portraits.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['image','partition','pilote','statut','visages','relance','secondes'])
        for k,status,n,up,t,_ in rows:
            w.writerow([k,split[k],k in sample,status,n,up,t])
    summary = dict(manifest, total_seconds=total, cache_bytes=v.CACHE.stat().st_size,
                   images=len(rows), embeddings=sum(r[1]=='ok' for r in rows),
                   mean_ms=1000*np.mean([r[4] for r in rows]))
    (v.OUT/'bilan.json').write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__ == '__main__':
    main()
