"""Évaluation indépendante, aucune recherche de seuil."""
from contextlib import closing
import json
import sqlite3
import platform
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn import metrics as sk
from sklearn.metrics.pairwise import paired_distances
from . import vision as v
from . import verification as vf

OUT = v.ROOT/'data/reproduction/phase4'
SEED = 2026
REPS = 10000


def read_vector(db,key):
    row = db.execute('SELECT status,embedding FROM portraits WHERE image=?',(key,)).fetchone()
    if row is None:
        raise KeyError(key)
    s,blob = row
    if s!='ok':
        assert blob is None and s in ('absent','multiple','illisible')
        return s,None
    a = np.frombuffer(blob,'<f4')
    assert a.shape==(128,) and np.isfinite(a).all() and a.any()
    return s,a


def predict(p,cache,cfg):
    threshold=cfg['threshold']
    df=p.copy()
    df['threshold']=threshold
    df['distance']=[vf.cosine(cache[a][1],cache[b][1]) if valid else np.nan
                    for a,b,valid in zip(p.a,p.b,p.usable)]
    df['truth']=np.where(df.positive==1,'MATCH','NO MATCH')
    df['decision']=[vf.decision(d,threshold) for d in df.distance]
    df['outcome']=['INCONCLUSIVE' if not r.usable else
                   ('T' if r.truth==r.decision else 'F')+('P' if r.decision=='MATCH' else 'N')
                   for r in df.itertuples()]
    ok=df[df.usable]
    x,y=[np.stack([cache[k][1] for k in ok[c]]).astype(float) for c in ('a','b')]
    ref=paired_distances(x,y,metric='cosine')
    np.testing.assert_allclose(ok.distance,ref,atol=1e-12,rtol=0)
    assert np.array_equal(ref<=threshold,ok.decision=='MATCH')
    assert df.distance.isna().equals(~df.usable)
    return df


def groups(df):
    # Partition connectée calculée avant retrait des chemins nominatifs.
    if 'bloc' in df:
        labels = df.bloc.to_numpy(dtype=int)
        assert np.array_equal(np.unique(labels), np.arange(labels.max()+1))
        return int(labels.max()+1), labels
    # Les arêtes relient les identités. Deux paires reliées restent dans le même bloc.
    x,y = [df[c].str.split('/').str[0] for c in ('a','b')]
    ids = {k:i for i,k in enumerate(sorted(set(x)|set(y)))}
    graph = coo_matrix((np.ones(len(df)),(x.map(ids),y.map(ids))),shape=(len(ids),len(ids)))
    n,labels = connected_components(graph,directed=False)
    return n,labels[x.map(ids)]


def rates(tp,tn,fp,fn,total,auc):
    n=tp+tn+fp+fn
    sens=tp/(tp+fn)
    spec=tn/(tn+fp)
    return dict(accuracy=(tp+tn)/n,balanced_accuracy=(sens+spec)/2,precision=tp/(tp+fp),
                recall=sens,specificity=spec,f1=2*tp/(2*tp+fp+fn),far=fp/(fp+tn),frr=fn/(fn+tp),
                tpr=sens,fpr=fp/(fp+tn),auc=auc,coverage=n/total,inconclusive=(total-n)/total,
                correct_all=(tp+tn)/total)


def bootstrap(df):
    """Bootstrap percentile par composantes d’identités. AUC pondérée, ex æquo à moitié."""
    n,g=groups(df)
    rng=np.random.default_rng(SEED)
    columns=['TP','TN','FP','FN','INCONCLUSIVE']
    matrix=pd.crosstab(g,df.outcome).reindex(index=range(n),columns=columns,fill_value=0).to_numpy()
    # Trier par distance croissante. Une négative contribue pour chaque positive plus proche.
    ok=df[df.usable].sort_values('distance')
    _,first=np.unique(ok.distance.to_numpy(),return_index=True)
    y=ok.positive.to_numpy()
    samples=[]
    for start in range(0,REPS,200):
        w=rng.multinomial(n,np.full(n,1/n),size=min(200,REPS-start))
        counts=w@matrix
        weights=w[:,g[ok.index]]
        pos=np.add.reduceat(weights*y,first,axis=1)
        neg=np.add.reduceat(weights*(1-y),first,axis=1)
        auc=((np.cumsum(pos,axis=1)-pos*.5)*neg).sum(axis=1)/(pos.sum(axis=1)*neg.sum(axis=1))
        samples.append(pd.DataFrame(rates(*counts[:,:4].T,counts.sum(axis=1),auc)))
    draws=pd.concat(samples)
    assert np.isfinite(draws.to_numpy()).all()
    return {k:list(map(float,np.quantile(draws[k],[.025,.975]))) for k in draws},n,int(np.bincount(g).max())


def evaluate(df,cfg,audit):
    ok=df[df.usable]
    y=ok.positive.to_numpy()
    pred=(ok.decision=='MATCH').astype(int).to_numpy()
    matrix=sk.confusion_matrix(y,pred,labels=[0,1])
    tn,fp,fn,tp=map(int,matrix.ravel())
    auc=float(sk.roc_auc_score(y,-ok.distance))
    metrics=rates(tp,tn,fp,fn,len(df),auc)
    for k,func in [('accuracy',sk.accuracy_score),('balanced_accuracy',sk.balanced_accuracy_score),
                   ('precision',sk.precision_score),('recall',sk.recall_score),('f1',sk.f1_score)]:
        np.testing.assert_allclose(metrics[k],func(y,pred))
    assert np.isclose(metrics['correct_all'],metrics['coverage']*metrics['accuracy'])
    assert np.isclose(metrics['far']+metrics['specificity'],1) and np.isclose(metrics['frr']+metrics['recall'],1)
    intervals,n,biggest=bootstrap(df)
    return dict(dataset='LFW Deep Funneled DevTest',method=cfg['method'],threshold=cfg['threshold'],
                threshold_sha256=vf.SHA,cache_sha256=cfg['cache_sha256'],audit=audit,
                counts=dict(initial=len(df),usable=len(ok),excluded=len(df)-len(ok),tp=tp,tn=tn,fp=fp,fn=fn),
                metrics=metrics,ci95=intervals,bootstrap=dict(method='identity connected components, percentile',
                seed=SEED,repetitions=REPS,components=n,largest_component_pairs=biggest)),matrix


def comparison(cfg,result):
    train=cfg['calibration_metrics'].copy()
    train.update(specificity=1-train['far'],coverage=cfg['used_pairs']/cfg['initial_pairs'],
                 inconclusive=cfg['excluded_pairs']/cfg['initial_pairs'],
                 correct_all=(train['tp']+train['tn'])/cfg['initial_pairs'])
    t=pd.DataFrame({'DevTrain':train,'DevTest':result['metrics']}).loc[list(result['metrics'])]
    t['delta']=t.DevTest-t.DevTrain
    return t


def benchmark(df):
    """Temps en ms par paire complète, après 10 échauffements. Aucun ajout au cache."""
    from time import perf_counter_ns
    pool=df[df.usable]
    sample=pd.concat([pool[pool.positive==l].sample(55,random_state=SEED+l) for l in (1,0)])
    sample=sample.sort_values('positive',ascending=False)
    # Alterner les classes pendant l'échauffement et la mesure.
    sample=sample.iloc[np.arange(110).reshape(2,55).T.ravel()]
    records=[]
    with closing(sqlite3.connect(v.CACHE.as_uri()+'?mode=ro',uri=True)) as db:
        for i,r in enumerate(sample.itertuples()):
            live=vf.verify(v.BASE/r.a,v.BASE/r.b)
            start=perf_counter_ns()
            threshold=vf.locked()['threshold']
            x=read_vector(db,r.a)[1]
            y=read_vector(db,r.b)[1]
            d=vf.cosine(x,y)
            out=vf.decision(d,threshold)
            elapsed=(perf_counter_ns()-start)/1e6
            assert out==r.decision==live['decision']
            np.testing.assert_allclose([d,live['distance']],r.distance,atol=1e-12,rtol=0)
            if i>=10:
                records.append(dict(id=r.id,**live['ms'],total_cache=elapsed))
    raw=pd.DataFrame(records).set_index('id')
    tab=pd.DataFrame(dict(mean_ms=raw.mean(),median_ms=raw.median(),p95_ms=raw.quantile(.95)))
    tab.index.name='operation'
    OUT.mkdir(parents=True, exist_ok=True)
    raw.to_csv(OUT/'benchmark_raw.csv')
    tab.to_csv(OUT/'benchmark_cpu.csv')
    (OUT/'benchmark_env.json').write_text(json.dumps(dict(platform=platform.platform(),arch=platform.machine(),
        python=platform.python_version(),seed=SEED,warmup=10,measurements=len(raw),unit='ms/pair',
        models='loaded',sqlite='read-only connection open',opencv_threads=v.cv2.getNumThreads()),indent=2))
    vf.locked()
    return tab
