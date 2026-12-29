"""Planches de contrôle du prétraitement. Toutes les photos viennent de DevTrain."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import cv2
from . import vision as v

INK, TEAL, CORAL, GRAY = '#17304a', '#087d78', '#c14828', '#486176'
FIG = v.ROOT/'data/reproduction/phase2/figures'


def canvas(title, sub, height=6):
    fig = plt.figure(figsize=(12,height), facecolor='white')
    fig.text(.04, 1-.43/height, title, color=INK, fontsize=19, weight='bold')
    fig.text(.04, 1-.76/height, sub, color=GRAY, fontsize=11)
    return fig


def export(fig, name):
    FIG.mkdir(parents=True,exist_ok=True)
    path = FIG/(name+'.png')
    fig.savefig(path, dpi=300, facecolor='white')
    plt.close(fig)
    return path


def photo(ax, rgb, rects=(), points=None):
    ax.imshow(rgb, interpolation='bilinear')
    ax.axis('off')
    for r in rects:
        ax.add_patch(Rectangle((r.left(),r.top()),r.width(),r.height(),
                               ec='#35f7c3',fill=False,lw=2))
    if points:
        x,y = zip(*points)
        ax.scatter(x,y,s=42,c='#ffe55e',edgecolors=INK,lw=1)
    ax.set(xlim=(-.5,rgb.shape[1]-.5),ylim=(rgb.shape[0]-.5,-.5))


def label(key):
    return Path(key).parent.name.replace('_',' ')


def gallery(keys):
    f=canvas('Les 20 portraits du pilote','DevTrain   /   Graine 2026   /   Images originales Deep Funneled, 250 × 250 px',10)
    axes=f.subplots(4,5)
    f.subplots_adjust(.04,.04,.96,.90,wspace=.04,hspace=.18)
    for ax,key in zip(axes.flat,keys):
        photo(ax,cv2.cvtColor(cv2.imread(str(v.BASE/key)),cv2.COLOR_BGR2RGB))
        ax.set_title(label(key),fontsize=10,color=INK,pad=4)
    return export(f,'01_pilote')


def stages(keys):
    f=canvas('Du portrait au visage aligné','DevTrain   /   Cadre HOG en vert   •   Quatre coins des yeux et un point nasal en jaune',9)
    axes=f.subplots(3,4)
    f.subplots_adjust(.04,.03,.96,.85,wspace=.04,hspace=.05)
    for ax,title in zip(axes[0],['Original','Détection','Cinq repères','Alignement  ·  150 × 150']):
        ax.set_title(title,color=INK,fontsize=12,pad=10)
    for row,k in zip(axes,keys):
        rgb,boxes,pts,chip,_=v.describe(k,True)
        photo(row[0],rgb)
        photo(row[1],rgb,boxes)
        photo(row[2],rgb,points=pts)
        photo(row[3],chip)
    return export(f,'02_alignement')


def comparisons(chosen):
    f=canvas('Deux types de paires dans DevTrain','Les légendes proviennent des fichiers de paires. Les quatre portraits sont alignés à 150 × 150 px.',4.55)
    for i,(x,y) in enumerate(chosen):
        left=.04+.48*i
        f.text(left,.71,['Même identité','Identités différentes'][i],fontsize=13,color=TEAL,weight='bold')
        for j,k in enumerate((x,y)):
            ax=f.add_axes([left+.222*j,.12,.215,.55])
            photo(ax,v.describe(k,True)[3])
            f.text(left+.222*j+.1075,.065,label(k),ha='center',color=INK,fontsize=10)
    return export(f,'03_paires')


def vector(k,z):
    f=canvas('Les 128 composantes du descripteur',f'{label(k)}   /   DevTrain   /   Sortie brute de ResNet, sans normalisation supplémentaire',5.6)
    ax=f.add_axes([.095,.16,.86,.61])
    x=np.arange(1,129)
    ax.bar(x,z,width=.82,color=np.where(z>=0,TEAL,CORAL))
    ax.axhline(0,color=INK,lw=.8)
    ax.set(xlim=(0,129),xticks=[1,16,32,48,64,80,96,112,128],xlabel='Indice de la composante',ylabel='Valeur')
    ax.grid(axis='x',visible=False)
    return export(f,'04_vecteur')


def exceptions(df):
    f=canvas('Pourquoi certains portraits sont écartés','DevTrain   /   Une boîte est une proposition du détecteur. Plusieurs propositions rendent le choix ambigu.',4.8)
    axes=f.subplots(1,4)
    f.subplots_adjust(.04,.06,.96,.68,wspace=.05)
    train=df[df.partition=='DevTrain']
    for ax,k in zip(axes, list(train[train.statut=='absent'].index[:2])+list(train[train.statut=='multiple'].index[:2])):
        rgb,boxes,*_=v.describe(k,True)
        photo(ax,rgb,boxes)
        ax.set_title(f'{len(boxes)} détections',color=CORAL,fontsize=12)
    return export(f,'05_exclusions')


def failures(table):
    f=canvas('Exclusions par partition','Nombre de portraits sans descripteur   /   Chaque image est comptée une fois, après relance éventuelle.',4.7)
    axes=f.subplots(1,2)
    f.subplots_adjust(.18,.15,.95,.65,wspace=.25)
    cols=['absent','multiple','illisible']
    for i,(ax,(d,row)) in enumerate(zip(axes,table.iterrows())):
        vals=row[cols]
        bars=ax.barh(range(3),vals,color=[CORAL,INK,GRAY],height=.52)
        ax.bar_label(bars,padding=5)
        ax.set_xlim(0,table[cols].max().max()*1.22)
        ax.set_yticks(range(3),['Aucune détection','Plusieurs boîtes','Lecture impossible'] if i==0 else ['']*3)
        ax.invert_yaxis()
        ax.grid(axis='y',visible=False)
        ax.set_title(f'{d}   /   {vals.sum()} sur {row.sum()}',fontsize=12,color=INK)
    return export(f,'06_echecs')


def timing(ms):
    f=canvas('Durée du traitement par portrait',f'{len(ms):,} images   /   Lecture, détection, alignement et extraction si applicable   /   CPU'.replace(',',' '),5.8)
    ax=f.add_axes([.095,.16,.86,.62])
    ax.hist(ms,bins=70,color=TEAL)
    ax.set_yscale('log')
    ax.grid(axis='x',visible=False)
    for q,col,tag in [(.5,INK,'Médiane'),(.95,CORAL,'95ᵉ percentile')]:
        value=np.quantile(ms,q)
        ax.axvline(value,ls='--',color=col,lw=1.6,label=f'{tag}   {value:.2f} ms')
    ax.set(xlabel='Durée par image (ms)',ylabel='Effectif (échelle logarithmique)')
    ax.legend(loc='upper right',frameon=True)
    return export(f,'07_durees')
