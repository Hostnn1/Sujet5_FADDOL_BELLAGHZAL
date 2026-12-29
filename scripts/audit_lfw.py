"""Audit brut de LFW, à exécuter après scripts/reproduire.py."""
from pathlib import Path
from hashlib import sha256
from PIL import Image
import csv
import pandas as pd

root = Path(__file__).resolve().parents[1]
raw = root/'data/raw'
out = root/'data/reproduction/audit'
out.mkdir(exist_ok=True, parents=True)

def rows(name):
    with (raw/(name+'.csv')).open(newline='',encoding='utf8') as f:
        return list(csv.reader(f))[1:]

counts = pd.read_csv(raw/'lfw_allnames.csv').set_index('name').images
assert counts.index.is_unique
def key(name,i):
    return f'{name}/{name}_{int(i):04d}.jpg'
def expected(series):
    return {key(n,i) for n,k in series.items() for i in range(1,k+1)}
base = raw/'lfw-deepfunneled/lfw-deepfunneled'
inventory = []
for p in sorted(base.rglob('*.jpg')):
    with Image.open(p) as im:
        im.load()
        assert im.format == 'JPEG'
        inventory.append((p.relative_to(base).as_posix(), *im.size, im.mode,
                          sha256(p.read_bytes()).hexdigest(),
                          sha256(im.convert('RGB').tobytes()).hexdigest()))
images = pd.DataFrame(inventory,columns=['image','largeur','hauteur','mode','octets','pixels']).set_index('image')
images.to_csv(out/'inventaire.csv')
actual = set(images.index)
print('Absentes',len(expected(counts)-actual),'En trop',len(actual-expected(counts)))
print(images.value_counts(['largeur','hauteur','mode']).to_string())
print('Copies supplémentaires',len(images)-images[['octets','pixels']].nunique())
assert actual == expected(counts)

dev = ['DevTrain','DevTest']
people = {d:{n:int(k) for n,k in rows('people'+d)} for d in dev}
folds = [{}]
for n,k in rows('people'):
    if not n and not k:
        folds.append({})
    else:
        assert n not in folds[-1]
        folds[-1][n]=int(k)
assert len(folds)==10
labels = [f'Pli {i+1:02}' for i in range(10)]
people.update(zip(labels,folds))
def parse(r):
    if len(r)==3 or not r[3]:
        return r[0],r[1],r[0],r[2]
    return tuple(r)
pairs = {}
for d in dev:
    pairs[d] = [parse(r) for prefix in ['match','mismatch'] for r in rows(prefix+'pairs'+d)]
allpairs = rows('pairs')
assert len(allpairs)==6000
for i,d in enumerate(labels):
    pairs[d]=list(map(parse,allpairs[i*600:(i+1)*600]))
for sets in [dev,labels]:
    combined = {n:k for d in sets for n,k in people[d].items()}
    print('Identités répétées entre groupes',sum(len(people[d]) for d in sets)-len(combined))
    print('Écarts avec le catalogue',len(set(combined.items()) ^ set(counts.items())))

summary, files, unique = {}, {}, {}
for d, group in pairs.items():
    files[d] = expected(people[d])
    unique[d] = set()
    used = set()
    pos = 0
    for j,(a,i,b,k) in enumerate(group):
        x,y = key(a,i),key(b,k)
        assert (a==b)==(j<len(group)//2) and x!=y
        pos += a==b
        unique[d].add(tuple(sorted((x,y))))
        used.update([x,y])
    summary[d] = [len(people[d]),len(files[d]),len(used),pos,len(group)-pos,
                  len(used-actual),len(used-files[d]),len(group)-len(unique[d])]
stats = pd.DataFrame.from_dict(summary,orient='index',columns=[
    'Identités','Photos','Utilisées','Positives','Négatives','Absentes','Hors groupe','Doublons'])
stats.to_csv(out/'protocoles.csv')
print(stats.to_string())


a,b = dev
print('Intersections DevTrain / DevTest')
for label,sets in [('Identités',people),('Chemins',files),('Paires',unique)]:
    print(label,len(set(sets[a]) & set(sets[b])))
for col in ['octets','pixels']:
    hashes = [set(images.loc[sorted(files[d]),col]) for d in dev]
    print(col,len(hashes[0] & hashes[1]))
view2 = set.union(*(unique[d] for d in labels))
for d in dev:
    print('Paires communes avec la vue 2',d,len(unique[d] & view2))


# Confronter les totaux aux tableaux publiés, sans publier les chemins.
pd.testing.assert_frame_equal(stats, pd.read_csv(root/'reports/protocoles.csv', index_col=0))
assert not set(people[a]).intersection(people[b])
assert all(not (set(images.loc[sorted(files[a]),c]) & set(images.loc[sorted(files[b]),c]))
           for c in ('octets','pixels'))
assert [len(unique[d] & view2) for d in dev] == [525,233]
print("Inventaire et partitions conformes.")
