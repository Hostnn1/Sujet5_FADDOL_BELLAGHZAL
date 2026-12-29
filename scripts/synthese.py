"""Exporter le bilan de couverture, sans score ni comparaison de vecteurs."""
from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import vision as v

df = pd.read_csv(v.OUT/'portraits.csv', index_col=0)
groups, protocol = v.protocols()
assert set(df.index) == set().union(*groups.values())
records = []
for name, a in [*df.groupby('partition',sort=False), ('Ensemble',df)]:
    pairs = [(x,y) for part,_,x,y in protocol if part == name or name == 'Ensemble']
    ok = set(a.query("statut == 'ok'").index)
    records.append(dict(
        partition=name, images=len(a), boites_presentes=int((a.visages>0).sum()),
        absences=int((a.statut=='absent').sum()), multiples=int((a.visages>1).sum()),
        illisibles=int((a.statut=='illisible').sum()), embeddings=len(ok),
        couverture_pct=100*len(ok)/len(a), detection_pct=100*(a.visages>0).mean(),
        moyenne_ms=a.secondes.mean()*1000, paires=len(pairs),
        paires_completes=sum(x in ok and y in ok for x,y in pairs)))
pd.DataFrame(records).to_csv(v.OUT/'synthese.csv',index=False,float_format='%.5f')
df[df.statut!='ok'].to_csv(v.OUT/'exclusions.csv')
