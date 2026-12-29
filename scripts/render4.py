"""Réexporter les planches avec les résultats déjà calculés."""
import sys
import json
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src import plots4 as g
from src.evaluation import OUT,integrity
integrity()
df=pd.read_csv(OUT/'predictions.csv')
mat=pd.read_csv(OUT/'confusion_matrix.csv',index_col=0).to_numpy()
comp=pd.read_csv(OUT/'comparaison.csv',index_col=0)
r=json.loads((OUT/'metrics.json').read_text())
for flag in (False,True):
    g.confusion(mat,flag)
    g.curve(df,r,flag)
g.distribution(df,r)
g.comparison(comp)
g.errors(comp,r)
g.outcomes(df)
for group in ('correct','errors','impossible'):
    g.gallery(df,group)
