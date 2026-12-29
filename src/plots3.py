"""Planches de calibration DevTrain, exportées à 300 ppp."""
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np
from .calibration import OUT, METHODS, NAMES, density

NAVY,TEAL,ORANGE,SLATE = '#17304a','#087d78','#c14828','#486176'
COL = [TEAL,ORANGE]
CLS = ['Même identité','Identités différentes']


def canvas(title,subtitle,n=2,height=5.8):
    f,axes = plt.subplots(1,n,figsize=(12,height),squeeze=False)
    f.subplots_adjust(left=.078,right=.966,bottom=.225,top=.742,wspace=.29)
    f.text(.045,.90,title,fontsize=18,weight='bold',color=NAVY)
    f.text(.045,.834,'LFW   /   DevTrain     •     '+subtitle,color=SLATE,fontsize=11)
    for ax in axes[0]:
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#dfe7ed',lw=.7)
        ax.tick_params(labelsize=9,colors=NAVY)
        ax.spines[['top','right']].set_visible(False)
        ax.spines[['bottom','left']].set_color('#aac0cb')
    return f,axes[0]


def save(f,name,note):
    f.text(.045,.038,note,fontsize=10,color=NAVY)
    path = OUT/'figures'/(name+'.png')
    path.parent.mkdir(exist_ok=True, parents=True)
    f.savefig(path,dpi=300,facecolor='white')
    plt.close(f)
    return path


def axes(ax,x,y):
    ax.set_xlabel(x,color=NAVY,fontsize=10)
    ax.set_ylabel(y,color=NAVY,fontsize=10)
    ax.legend(fontsize=9,frameon=True,facecolor='white',framealpha=.95,edgecolor='none')


def histogram(ok,i):
    m=METHODS[i]
    f,(ax,) = canvas('Distances '+['euclidiennes','cosinus'][i]+' par classe',
                     'Effectifs observés sur des intervalles de même largeur',1)
    bins=np.linspace(ok[m].min(),ok[m].max(),46)
    for lab,c,name in zip([1,0],COL,CLS):
        x=ok.loc[ok.positive==lab,m]
        ax.hist(x,bins=bins,color=c,edgecolor='white',alpha=.84,label=f'{name}  (n = {len(x)})')
        ax.axvline(x.median(),color=c,lw=1.6,ls='--')
    axes(ax,'Distance '+NAMES[i].lower(),'Nombre de paires')
    return save(f,f'0{i+1}_'+m,'Les pointillés indiquent les médianes. Les petites distances sont plus fréquentes pour une même identité.')


def densities(ok,picks=None):
    zoom=picks is not None
    f,aa=canvas('Décision au voisinage du seuil' if zoom else 'Densités des distances par classe',
                'Agrandissement des queues de distribution' if zoom else 'Noyau gaussien, largeur de Scott par classe')
    for ax,m,name in zip(aa,METHODS,NAMES):
        t,a,b=density(ok,m)
        for z,c,lab in zip([a,b],COL,CLS):
            ax.plot(t,z,color=c,lw=2,label=lab)
            ax.fill_between(t,0,z,color=c,alpha=.08)
        ax.fill_between(t,0,np.minimum(a,b),color=NAVY,alpha=.22)
        if zoom:
            tau=picks.loc[(m,'BA'),'seuil']
            span=.068 if m=='euclidean' else .015
            ax.set_xlim(tau-span,tau+span)
            ymax=max(np.maximum(a,b)[abs(t-tau)<=span])
            ax.set_ylim(0,1.45*ymax)
            ax.axvline(tau,color=NAVY,ls='--',label=f'Seuil BA  {tau:.6f}')
            ax.xaxis.set_major_locator(mt.MaxNLocator(5))
        else:
            ax.set_xlim(0,ok[m].max()*1.02)
            ax.set_ylim(0,max(a.max(),b.max())*1.32)
        axes(ax,'Distance '+name.lower(),'Densité')
        ax.legend(loc='upper center',ncol=2 if not zoom else 1,fontsize=8)
    return save(f,'09_seuils' if zoom else '03_densites',
        'À gauche du seuil inclus, la paire est acceptée. Les décisions utilisent les distances observées, sans lissage.' if zoom
        else 'La zone foncée représente la masse commune estimée. Sa taille dépend de la largeur du noyau.')


def boxes(ok):
    f,aa=canvas('Dispersion et valeurs extrêmes','Médiane, quartiles et moustaches à 1,5 fois l’écart interquartile')
    for ax,m,name in zip(aa,METHODS,NAMES):
        box=ax.boxplot([ok.loc[ok.positive==l,m] for l in (1,0)],patch_artist=True,
                       tick_labels=CLS,widths=.45,medianprops=dict(color=NAVY,lw=2),
                       flierprops=dict(marker='o',markersize=3,markeredgecolor=SLATE))
        for item,c,lab in zip(box['boxes'],COL,CLS):
            item.set(facecolor=c,alpha=.72,label=lab)
        ax.set_ylim(top=ok[m].max()*1.2)
        axes(ax,'Classe de référence','Distance '+name.lower())
        ax.legend(loc='upper left',fontsize=8)
    return save(f,'04_boites','Les moitiés centrales sont séparées. Les valeurs extrêmes ne sont pas retirées de la calibration.')


def balanced(curves,picks):
    f,aa=canvas('Balanced Accuracy selon le seuil','Une décision par paire avec la convention distance ≤ seuil')
    for ax,m,name in zip(aa,METHODS,NAMES):
        r=curves[m]
        b=picks.loc[(m,'BA')]
        ax.plot(r.seuil,100*r.balanced_accuracy,c=TEAL,lw=2,label='Balanced Accuracy')
        ax.axvline(b.seuil,ls='--',color=NAVY,lw=1)
        ax.scatter(b.seuil,100*b.balanced_accuracy,c=ORANGE,zorder=3,label=f'Maximum à {b.seuil:.6f}')
        ax.set_ylim(47,103)
        axes(ax,'Seuil de distance '+name.lower(),'Balanced Accuracy (%)')
        ax.legend(loc='lower center',fontsize=9)
    return save(f,'05_balanced_accuracy','Un seuil trop bas augmente les rejets de paires positives. Un seuil trop haut accepte davantage de paires négatives.')


def roc(curves,details):
    f,aa=canvas('Courbes ROC et aire sous la courbe','Vue complète à gauche et agrandissement des faibles taux de fausse acceptation à droite')
    for i,ax in enumerate(aa):
        for m,c,style,name in zip(METHODS,COL,['-','--'],NAMES):
            r=curves[m]
            ax.step(100*r.fpr,100*r.tpr,where='post',lw=1.8,color=c,ls=style,
                    label=f'{name}   AUC {details.loc[m,"auc"]:.6f}')
        if i:
            ax.set(xlim=(-.04,3),ylim=(95,100.15))
        else:
            ax.plot([0,100],[0,100],ls=':',color=SLATE,label='Hasard')
            ax.set(xlim=(-1,101),ylim=(-1,102))
        axes(ax,'FPR · fausses acceptations (%)','TPR · vrais positifs (%)')
        ax.legend(loc='lower right',fontsize=8)
    return save(f,'06_roc','Les deux aires sont proches de 1. La vue agrandie montre que le classement local varie avec le taux de fausses acceptations.')


def crossings(curves,details):
    f,aa=canvas('Équilibre des deux taux d’erreur','Interpolation locale entre deux points de fonctionnement adjacents')
    for ax,m,name in zip(aa,METHODS,NAMES):
        r=curves[m]
        z=details.loc[m]
        for key,c in zip(['far','frr'],[ORANGE,TEAL]):
            ax.plot(r.seuil,100*r[key],lw=1.8,color=c,label=key.upper())
        ax.scatter(z.seuil_eer_interpole,100*z.eer,color=NAVY,zorder=4,label=f'EER {100*z.eer:.4f} %')
        ax.axvline(z.seuil_eer_interpole,color=NAVY,lw=.8,ls='--')
        span=.043 if m=='euclidean' else .012
        ax.set(xlim=(z.seuil_eer_interpole-span,z.seuil_eer_interpole+span),ylim=(0,5))
        ax.xaxis.set_major_locator(mt.MaxNLocator(5))
        axes(ax,'Seuil de distance '+name.lower(),'Taux d’erreur (%)')
        ax.legend(loc='upper right',fontsize=8)
    return save(f,'07_eer','L’intersection est interpolée. Un seuil déterministe sur les observations ne donne pas forcément deux taux identiques.')


def compare(picks):
    f,aa=canvas('Comparaison aux seuils de Balanced Accuracy maximale','Échelles agrandies à gauche et effectifs bruts à droite')
    for ax,cols,labs in zip(aa,[['balanced_accuracy','precision','recall','f1'],['fp','fn']],
                           [['BA','Précision','Rappel','F1'],['Fausses acceptations','Faux rejets']]):
        rates=len(cols)==4
        for j,(m,c,name) in enumerate(zip(METHODS,COL,NAMES)):
            x=np.arange(len(cols))+(j-.5)*(.22 if rates else .32)
            y=picks.loc[(m,'BA'),cols].to_numpy(float)
            if rates:
                ax.scatter(x,100*y,s=52,color=c,label=name)
            else:
                bars=ax.bar(x,y,width=.30,color=c,label=name)
                ax.bar_label(bars,padding=2)
        ax.set_xticks(range(len(labs)),labs)
        ax.set_ylim((99.04,99.40) if rates else (0,12))
        axes(ax,'Indicateur' if rates else 'Type d’erreur','Score (%)' if rates else 'Nombre de paires')
        ax.legend(loc='upper center',ncol=2,fontsize=8)
    return save(f,'08_comparaison','Le cosinus compte une fausse acceptation de moins, à rappel identique. Cet écart sur DevTrain ne démontre pas une supériorité générale.')


def coverage(counts):
    f,(ax,)=canvas('Paires disponibles pour la calibration','Deux portraits exploitables sont nécessaires par paire',1)
    for i,(col,c,label) in enumerate(zip(['retenues','exclues'],[TEAL,ORANGE],['Retenues','Exclues'])):
        left=0 if i==0 else counts.retenues.values
        bars=ax.barh([0,1],counts[col].values,left=left,height=.52,color=c,label=label)
        ax.bar_label(bars,label_type='center',color='white',weight='bold')
    ax.set_yticks([0,1],['Négatives','Positives'])
    ax.set_xlim(0,1100)
    ax.set_ylim(-.5,1.85)
    axes(ax,'Nombre de paires avant exclusion','Classe')
    ax.legend(loc='upper center',ncol=2)
    return save(f,'00_effectifs','Les deux classes perdent presque autant de paires. Cela ne suffit pas à exclure un biais de sélection.')
