"""Calibration sur les seules paires officielles de DevTrain, sans inférence."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.metrics.pairwise import paired_distances
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'data/reproduction/phase3'
METHODS = ('euclidean','cosine')
NAMES = ('Euclidienne','Cosinus')


def distances(pairs,vectors):
    ok = pairs.loc[pairs.incluse].copy()
    x,y = [np.stack([vectors[k] for k in ok[s]]) for s in ('a','b')]
    ok['euclidean'] = np.linalg.norm(x-y,axis=1)
    ok['cosine'] = 1 - np.sum(x*y,axis=1)/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1))
    errors = {}
    for m in METHODS:
        ref = paired_distances(x,y,metric=m)
        np.testing.assert_allclose(ok[m],ref,rtol=0,atol=1e-12)
        errors[m] = float(np.abs(ok[m]-ref).max())
        assert np.isfinite(ok[m]).all() and (ok[m]>=0).all()
    return ok,errors


def density(ok,m):
    """KDE gaussienne sur R, largeur déterminée par Scott par classe."""
    kde = [gaussian_kde(ok.loc[ok.positive==label,m],bw_method='scott') for label in (1,0)]
    margin = 6*max(np.sqrt(k.covariance.item()) for k in kde)
    grid = np.linspace(ok[m].min()-margin,ok[m].max()+margin,4097)
    return grid, *(k(grid) for k in kde)


def stats(ok):
    rows, overlap = [], []
    for m in METHODS:
        for label,group in ok.groupby('positive'):
            x = group[m]
            rows.append(dict(methode=m,positive=label,n=len(x),moyenne=x.mean(),
                             ecart_type=x.std(ddof=1),minimum=x.min(),maximum=x.max(),
                             **dict(zip(['p025','q1','mediane','q3','p975'],x.quantile([.025,.25,.5,.75,.975])))))
        t,a,b = density(ok,m)
        lo = ok.groupby('positive')[m].min().max()
        hi = ok.groupby('positive')[m].max().min()
        overlap.append(dict(methode=m,debut=lo,fin=hi,ovl_kde=np.trapezoid(np.minimum(a,b),t)))
    return pd.DataFrame(rows),pd.DataFrame(overlap)


def sweep(y,d):
    """Une ligne par ensemble de décisions possible, ex æquo groupés."""
    values,ids = np.unique(d,return_inverse=True)
    mid = values[:-1]+np.diff(values)/2
    mid = np.where(mid<values[1:],mid,values[:-1])
    t = np.r_[np.nextafter(values[0],-np.inf),mid,values[-1]]
    def cum(label):
        return np.r_[0,np.cumsum(np.bincount(ids[y==label],minlength=len(values)))]
    tp,fp = cum(1),cum(0)
    p,n = int(tp[-1]),int(fp[-1])
    fn,tn = p-tp,n-fp
    far,frr = fp/n,fn/p
    recall = tp/p
    precision = np.divide(tp,tp+fp,out=np.zeros_like(far),where=(tp+fp)>0)
    # Le numérateur entier évite les ambiguïtés d'arrondi dans les égalités.
    score = tp*n+tn*p
    result = pd.DataFrame(dict(seuil=t,tp=tp,tn=tn,fp=fp,fn=fn,accuracy=(tp+tn)/(p+n),
        balanced_accuracy=score/(2*p*n),precision=precision,recall=recall,f1=2*tp/(2*tp+fp+fn),
        far=far,frr=frr,tpr=recall,fpr=far))
    assert np.allclose(result.balanced_accuracy,1-(far+frr)/2)
    assert np.all(np.diff(far)>=0) and np.all(np.diff(frr)<=0)
    # Premier maximum = plus petit FAR puis plus petit seuil.
    best = np.argmax(score)
    safe = np.argmax(np.where(100*fp<=n,tp,-1))
    gap = fp*p-fn*n
    near = np.argmin(np.abs(gap))
    right = int(np.searchsorted(gap,0))
    left = right-1
    w = -gap[left]/(gap[right]-gap[left])
    def interpolate(z):
        return z[left]+w*(z[right]-z[left])
    eer = interpolate(far)
    assert abs(eer-interpolate(frr))<1e-14
    area = metrics.roc_auc_score(y,-d)
    assert np.isclose(area,np.trapezoid(recall,far))
    selected = result.iloc[[best,near,safe]].copy()
    selected.index = ['BA','EER_discret','FAR_1pct']
    for _,r in selected.iterrows():
        pred = (d<=r.seuil).astype(int)
        tn0,fp0,fn0,tp0 = metrics.confusion_matrix(y,pred,labels=[0,1]).ravel()
        assert (tn0,fp0,fn0,tp0)==(r.tn,r.fp,r.fn,r.tp)
        np.testing.assert_allclose([metrics.accuracy_score(y,pred),metrics.balanced_accuracy_score(y,pred),
            metrics.precision_score(y,pred,zero_division=0),metrics.recall_score(y,pred),metrics.f1_score(y,pred),
            fp0/(fp0+tn0),fn0/(fn0+tp0)], r[['accuracy','balanced_accuracy','precision','recall','f1','far','frr']])
    extra = dict(auc=area,eer=eer,seuil_eer_interpole=interpolate(t),seuil_gauche=t[left],seuil_droit=t[right],
                 nombre_maxima=int(sum(score==score.max())))
    return result,selected,extra


def calibrate(ok):
    y = ok.positive.to_numpy()
    curves, selected, extra = {}, {}, {}
    for m in METHODS:
        curves[m],selected[m],extra[m] = sweep(y,ok[m].to_numpy())
    picks = pd.concat(selected,names=['methode','objectif'])
    details = pd.DataFrame(extra).T
    winner = min(METHODS,key=lambda m:(-selected[m].loc['BA','balanced_accuracy'],
                                      selected[m].loc['BA','far'],METHODS.index(m)))
    return curves,picks,details,winner


