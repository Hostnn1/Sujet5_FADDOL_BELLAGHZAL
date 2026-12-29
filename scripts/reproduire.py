"""Contrôle facultatif sur l’archive LFW. Ne remplace aucun résultat de référence."""
from contextlib import closing
from pathlib import Path
import argparse
import sqlite3
import json
import sys
import zipfile
import numpy as np
import pandas as pd
from preparer import ROOT, modeles
from src import vision as v, verification as vf, calibration as cal, evaluation as ev

OUT = ROOT/'data/reproduction'
REF = ROOT/'reports'


def lire(archive):
    audit = json.loads((REF/'audit.json').read_bytes())
    if v.digest(archive) != audit['archive_sha256']:
        raise ValueError('Cette reproduction complète exige la copie exacte de la phase 1.')
    v.RAW.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            dest = v.RAW / info.filename
            if not dest.resolve().is_relative_to(v.RAW.resolve()) or info.is_dir():
                raise ValueError('Chemin non conforme')
            dest.parent.mkdir(parents=True,exist_ok=True)
            data = z.read(info)
            if not dest.exists():
                with dest.open('xb') as f:
                    f.write(data)
            elif dest.read_bytes() != data:
                raise ValueError('Fichier local différent, extraction interrompue')
    train, test = [set(pd.read_csv(v.RAW/f'people{part}.csv').name) for part in ('DevTrain','DevTest')]
    assert (len(train),len(test),len(train & test)) == (4038,1711,0)
    groups, pairs = v.protocols()
    assert [len(k) for k in groups.values()] == [3443,1549]
    for part,names in [('DevTrain',train),('DevTest',test)]:
        assert all(k.split('/')[0] in names for k in groups[part])
    assert len(list(v.BASE.rglob('*.jpg'))) == audit['images']
    print('Corpus, chemins et partitions contrôlés.')
    return groups, pairs


def extraire(keys, cfg):
    # Les temps et versions d’une nouvelle machine diffèrent de la session publiée.
    # Les calculs sont donc isolés dans data/, avec leur propre manifeste.
    import cv2, dlib
    manifest = json.dumps([cfg['models_sha256'],v.digest(Path(v.__file__)),cv2.__version__,
                           dlib.__version__,np.__version__,sys.version],sort_keys=True)
    if v.digest(Path(v.__file__)) != cfg['extractor_sha256']:
        raise ValueError('Code de vision modifié')
    v.CACHE.parent.mkdir(exist_ok=True,parents=True)
    with closing(sqlite3.connect(v.CACHE)) as db:
        db.execute('CREATE TABLE IF NOT EXISTS config(manifest TEXT)')
        db.execute('CREATE TABLE IF NOT EXISTS portraits(image TEXT PRIMARY KEY, status TEXT, faces INTEGER, up INTEGER, seconds REAL, embedding BLOB)')
        if not db.execute('SELECT count(*) FROM config').fetchone()[0]:
            db.execute('INSERT INTO config VALUES (?)',(manifest,))
            db.commit()
        if db.execute('SELECT manifest FROM config').fetchone()[0] != manifest:
            raise RuntimeError('Cache local incompatible avec cet environnement')
        done = {r[0] for r in db.execute('SELECT image FROM portraits')}
        todo = [k for k in keys if k not in done]
        if todo:
            v.load()
        for i in range(0,len(todo),20):
            with db:
                db.executemany('INSERT INTO portraits VALUES (?,?,?,?,?,?)',
                               [v.describe(k) for k in todo[i:i+20]])
        assert db.execute('PRAGMA integrity_check').fetchone()==('ok',)
        return {k:ev.read_vector(db,k) for k in keys}


def controle(pairs, cache, cfg, mesurer, set_train):
    # Rejouer les distances de calibration sans appeler la recherche de seuil.
    for part in ('DevTrain','DevTest'):
        frame = pd.DataFrame([(a,b,int(kind=='match')) for split,kind,a,b in pairs if split==part],
                             columns=['a','b','positive'])
        frame.insert(0,'id',np.arange(1,len(frame)+1))
        for side in 'ab':
            frame['status_'+side]=frame[side].map(lambda k:cache[k][0])
        frame['usable']=frame.status_a.eq('ok') & frame.status_b.eq('ok')
        if part=='DevTrain':
            ref=pd.read_csv(REF/'phase3/paires.csv')
            np.testing.assert_array_equal(frame.usable,ref.incluse)
            dist,_=cal.distances(frame.rename(columns={'usable':'incluse'}),
                                 {k:vec.astype(float) for k,(_,vec) in cache.items() if k in set_train and vec is not None})
            for m in cal.METHODS:
                np.testing.assert_allclose(dist[m],ref.loc[ref.incluse,m],atol=1e-5,rtol=0)
            print('Distances DevTrain vérifiées au seuil conservé.')
        else:
            pred=ev.predict(frame,cache,cfg)
            ref=pd.read_csv(REF/'phase4/predictions.csv')
            np.testing.assert_array_equal(pred.decision,ref.decision)
            np.testing.assert_allclose(pred.distance,ref.distance,atol=1e-5,rtol=0,equal_nan=True)
            measured,mat=ev.evaluate(pred,cfg,{})
            cible = json.loads((REF/'phase4/metrics.json').read_bytes())
            assert measured['counts'] == cible['counts']
            for nom, valeur in cible['metrics'].items():
                np.testing.assert_allclose(measured['metrics'][nom], valeur, atol=1e-12, rtol=0)
            print('DevTest vérifié, matrice observée',mat.tolist())
            print('Indicateurs conformes aux résultats de référence.')
            OUT.mkdir(exist_ok=True,parents=True)
            (OUT/'indicateurs.json').write_text(json.dumps(measured['metrics'],indent=2),encoding='utf-8')
            if mesurer:
                print(ev.benchmark(pred))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--complet',action='store_true',help='Étendre le pilote aux 4 992 portraits')
    parser.add_argument('--chronometrer',action='store_true',help='Ajouter une mesure locale avec --complet')
    args=parser.parse_args()
    if not __debug__:
        parser.error('Conserver les assertions Python.')
    modeles()
    cfg=vf.locked()
    groups,pairs=lire(args.archive)
    sample=v.pilot(groups)
    set_train=set(groups['DevTrain'])
    keys=sample+[k for names in groups.values() for k in names if k not in sample] if args.complet else sample
    cache=extraire(keys,cfg)
    print('Pilote, vecteurs valides sur 20',sum(cache[k][0]=='ok' for k in sample))
    if sum(cache[k][0]=='ok' for k in sample)!=19:
        raise ValueError('Pilote différent de la référence')
    if args.complet:
        controle(pairs,cache,cfg,args.chronometrer,set_train)
    assert vf.locked()==cfg
