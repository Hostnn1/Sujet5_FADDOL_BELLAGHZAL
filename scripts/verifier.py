"""Contrôle autonome du paquet. Aucun téléchargement ni calcul d’embeddings."""
import hashlib
import json
from pathlib import Path
import sys
import nbformat
from PIL import Image
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import verification as vf
from app import science


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    rapport = ROOT/'01_Rapport/rapport.pdf'
    if digest(rapport) != '3ea98b4eafb42db0b615a4ef19bd1f8e72f42cccca0a1991d893fbeafbaf00e3':
        raise RuntimeError('Rapport différent')
    for path in (ROOT/'reports').glob('phase*/resultats.sha256'):
        for line in path.read_text(encoding='ascii').splitlines():
            expected, rel = line.split('  ',1)
            assert digest(ROOT/rel) == expected, rel
    nb = nbformat.read(ROOT/'02_Notebook/FaceVerify_Walid_Faddol_Imane_Bellghzal.ipynb',4)
    nbformat.validate(nb)
    code = [c for c in nb.cells if c.cell_type == 'code']
    assert [c.execution_count for c in code] == list(range(1,len(code)+1))
    assert all(c.outputs and not any(o.output_type=='error' for o in c.outputs) for c in code)
    assert sum('image/png' in o.get('data',{}) for c in code for o in c.outputs)==24
    result=science.results()
    cfg=vf.locked()
    assert digest(ROOT/'src/vision.py') == cfg['extractor_sha256']
    for key,_ in science.CHARTS.values():
        with Image.open(science.checked('figures/'+key+'.png')) as im:
            im.verify()
    df=pd.read_csv(science.checked('predictions.csv'))
    assert df.distance.map(lambda x:vf.decision(x,cfg['threshold'])).equals(df.decision)
    assert df.outcome.value_counts().to_dict()==dict(TP=435,TN=465,FP=3,FN=7,INCONCLUSIVE=90)
    np.testing.assert_allclose([result['metrics'][k] for k in ('accuracy','coverage','correct_all')],
                               [900/910,910/1000,900/1000])
    print('Rapport, notebook exécuté, figures, décisions et seuil vérifiés.')
    if all(p.is_file() for p in vf.v.MODELS):
        vf.models()
        print('Modèles dlib chargés sur CPU.')
    else:
        print('Pour les photos, lancer python scripts/preparer.py')
    if not science.disponible():
        print('Exemples facultatifs à préparer selon 05_Documentation/Dataset.md')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Activer les assertions Python.')
    main()
