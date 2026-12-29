"""Chronométrage séparé de l'évaluation scientifique."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src import evaluation as ev
p,c,config,_,_=ev.prepare()
print(ev.benchmark(ev.predict(p,c,config)))
