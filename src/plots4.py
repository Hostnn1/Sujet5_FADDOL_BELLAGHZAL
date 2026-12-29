"""Figures DevTest construites à partir des décisions verrouillées."""
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,precision_recall_curve,auc
from .evaluation import OUT,v

INK,TEAL,RUST,GRAY='#17304a','#087d78','#c14828','#486176'
DIR=OUT/'figures'
DIR.mkdir(exist_ok=True, parents=True)
NOTES={
    1:'Deux portraits de la même personne, sous des éclairages différents.',
    501:'Identités distinctes. Le bas du second visage est partiellement masqué.',
    60:'Lunettes teintées et casquette sur la seconde vue. Distance proche du seuil.',
    96:'Regard vers le bas puis de côté. La coiffure et le cadrage changent.',
    148:'La première image paraît moins nette. Les orientations diffèrent.',
    215:'Bandeau, gants et expression changent entre les deux vues.',
    221:'Présence de lunettes sur la seconde vue et changement d’expression.',
    326:'Première vue floue et tête inclinée. La seconde paraît plus nette.',
    483:'Éclairage plus sombre à gauche. Expression et apparence différentes.',
    684:'Cordage devant le premier visage et lunettes sur le second.',
    710:'Les deux portraits présentent des lunettes. Les expressions diffèrent.',
    728:'Cadrage frontal comparable, arrière-plans et coiffures différents.',
    131:'Aucune boîte sur la première vue après relance. Pas de distance.',
    11:'Plusieurs boîtes sur la première vue. Aucune cible choisie.'
}


def frame(title,sub,n=1,h=5.8):
    f,aa=plt.subplots(1,n,figsize=(12,h),squeeze=False)
    f.subplots_adjust(left=.087,right=.96,top=.745,bottom=.215,wspace=.30)
    f.text(.045,.9,title,weight='bold',color=INK,fontsize=18)
    f.text(.045,.835,'LFW   /   DevTest     •     '+sub,color=GRAY,fontsize=11)
    for ax in aa[0]:
        ax.tick_params(colors=INK,labelsize=9)
        ax.spines[['top','right']].set_visible(False)
        ax.spines[['bottom','left']].set_color('#aabcc7')
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#dfe7ed',linewidth=.7)
    return f,aa[0]


def finish(f,key,note):
    path=DIR/(key+'.png')
    f.text(.045,.038,note,color=INK,fontsize=10)
    f.savefig(path,dpi=300,facecolor='white')
    plt.close(f)
    return path


def confusion(matrix,normal=False):
    val=matrix/matrix.sum(axis=1,keepdims=True) if normal else matrix
    title='Matrice de confusion normalisée' if normal else 'Matrice de confusion en effectifs'
    f,(ax,)=frame(title,'910 paires exploitables   /   Lignes par vérité terrain',h=6.2)
    ax.set_position([.16,.22,.47,.54])
    ax.grid(False)
    ax.imshow([[1,0],[0,1]],cmap=plt.matplotlib.colors.ListedColormap(['#fce7de',TEAL]),aspect='auto')
    for i,j in np.ndindex((2,2)):
        label=[['TN','FP'],['FN','TP']][i][j]
        text=f'{val[i,j]:.2%}' if normal else str(val[i,j])
        ax.text(j,i,label+'   '+text,ha='center',va='center',fontsize=15,weight='bold',color='white' if i==j else RUST)
    ax.set_xticks([0,1],['NO MATCH','MATCH'])
    ax.set_yticks([0,1],['Différentes','Identiques'])
    ax.set(xlabel='Décision du système',ylabel='Identités de référence')
    for i,(lab,col) in enumerate([('Décision correcte',TEAL),('Erreur de décision',RUST)]):
        f.text(.685,.55-i*.09,'■  '+lab,color=col,weight='bold',fontsize=12)
    return finish(f,'02_normalisee' if normal else '01_matrice',
                  'Chaque ligne totalise 100 %. Le taux de faux rejets dépasse celui des fausses acceptations.' if normal else
                  'Les 90 demandes sans décision sont exclues de la matrice. Dix erreurs subsistent parmi les 910 décisions.')


def curve(df,result,pr=False):
    ok=df[df.usable]
    m=result['metrics']
    if pr:
        y,x,_=precision_recall_curve(ok.positive,-ok.distance)
        px,py=m['recall'],m['precision']
        lab='Précision-rappel'
    else:
        x,y,_=roc_curve(ok.positive,-ok.distance,drop_intermediate=False)
        assert abs(auc(x,y)-m['auc'])<1e-12
        px,py=m['fpr'],m['tpr']
        lab=f"ROC   /   AUC {m['auc']:.6f}"
    f,aa=frame('Courbe précision-rappel' if pr else 'Courbe ROC et point de fonctionnement',
               'Vue complète et agrandissement   /   Score de classement = − distance cosinus',2)
    for i,ax in enumerate(aa):
        ax.plot(x*100,y*100,c=TEAL,lw=2,label=lab)
        ax.scatter(px*100,py*100,color=RUST,s=64,edgecolors='white',zorder=5,label='Seuil gelé')
        if i:
            ax.set(xlim=(94,100.2) if pr else (-.15,5),ylim=(94,100.3))
        else:
            if pr:
                ax.axhline(100*ok.positive.mean(),ls=':',color=GRAY,label='Prévalence positive')
            else:
                ax.plot([0,100],[0,100],':',color=GRAY,label='Hasard')
            ax.set(xlim=(-1,101),ylim=(-1,102))
        ax.set(xlabel='Rappel (%)' if pr else 'FPR (%)',ylabel='Précision (%)' if pr else 'TPR (%)')
        ax.legend(loc='lower left' if pr else 'lower right',fontsize=9)
    return finish(f,'04_precision_rappel' if pr else '03_roc',
                  f'Au seuil fixé sur DevTrain, le rappel vaut {m["recall"]:.2%} et la précision {m["precision"]:.2%}.' if pr else
                  'La courbe décrit le classement des scores. Le seul point de décision utilisé est celui fixé en phase 3.')


def distribution(df,result):
    t=result['threshold']
    f,aa=frame('Distances cosinus et seuil gelé','Distribution complète à gauche et voisinage du seuil à droite',2)
    for i,ax in enumerate(aa):
        lo,hi=(t-.034,t+.04) if i else (0,df.distance.max()*1.03)
        for truth,lab,col in [(1,'Même identité',TEAL),(0,'Identités différentes',RUST)]:
            ax.hist(df.loc[df.positive==truth,'distance'].dropna(),bins=np.linspace(lo,hi,36),alpha=.78,label=lab,color=col)
        ax.axvline(t,color=INK,ls='--',lw=1.6,label=f'Seuil  {t:.6f}')
        ax.set(xlabel='Distance cosinus',ylabel='Nombre de paires',xlim=(lo,hi))
        ax.set_ylim(top=ax.get_ylim()[1]*1.35)
        ax.legend(fontsize=8,loc='upper center')
    return finish(f,'05_distances','Les paires à gauche du seuil, égalité comprise, sont acceptées. Les distributions se recouvrent près de la frontière.')


def comparison(comp):
    f,(ax,)=frame('De la calibration au test indépendant','Échelle agrandie   /   Les deux partitions utilisent le même seuil')
    cols=['accuracy','balanced_accuracy','precision','recall','specificity','f1','auc']
    names=['Accuracy','BA','Précision','Rappel','Spécificité','F1','AUC × 100']
    for i,(name,col) in enumerate([('DevTrain',GRAY),('DevTest',TEAL)]):
        x=np.arange(len(cols))+(i-.5)*.21
        y=100*comp.loc[cols,name].values
        ax.scatter(x,y,s=75,c=col,label=name)
        for xx,yy in zip(x,y):
            ax.text(xx,yy+(.08 if not i else -.13),f'{yy:.2f}',ha='center',color=col,fontsize=9)
    ax.set_xticks(np.arange(len(cols)),names)
    ax.set(ylabel='Score sur 100',xlabel='Indicateur sur les paires exploitables',ylim=(98.05,100.35))
    ax.legend(ncol=2,loc='upper left')
    return finish(f,'06_comparaison','Le rappel diminue de 0,69 point. Les écarts reposent sur deux populations de paires différentes.')


def errors(comp,result):
    f,(ax,)=frame('Fausses acceptations et faux rejets','Barres d’incertitude sur DevTest   /   Bootstrap par groupes d’identités à 95 %')
    for i,(name,col) in enumerate([('DevTrain',GRAY),('DevTest',TEAL)]):
        x=np.arange(2)+(i-.5)*.32
        y=100*comp.loc[['far','frr'],name].values
        bars=ax.bar(x,y,width=.30,label=name,color=col)
        ax.bar_label(bars,fmt='%.3f',label_type='center',color='white',weight='bold')
        if i:
            ci=np.array([result['ci95'][k] for k in ('far','frr')]).T*100
            ax.errorbar(x+.118,y,yerr=np.abs(ci-y),fmt='none',ecolor=INK,capsize=4)
    ax.set_xticks([0,1],['FAR · fausses acceptations','FRR · faux rejets'])
    ax.set(xlabel='Type d’erreur',ylabel='Taux (%)',ylim=(0,3.1))
    ax.legend(loc='upper left')
    return finish(f,'07_far_frr','Trois fausses acceptations sont observées. La borne supérieure du FAR dépasse 1 %, malgré un taux ponctuel inférieur.')


def outcomes(df):
    f,(ax,)=frame('Les 1 000 demandes, y compris les exclusions','Répartition par vérité terrain   /   500 paires dans chaque classe')
    left=np.zeros(2)
    for name,col in [('MATCH',TEAL),('NO MATCH',INK),('INCONCLUSIVE',RUST)]:
        vals=[sum((df.truth==t)&(df.decision==name)) for t in ['NO MATCH','MATCH']]
        bars=ax.barh([0,1],vals,left=left,height=.46,color=col,label=name)
        for j,n in enumerate(vals):
            if n<20:
                ax.text(left[j]+n/2,j+.28,str(n),ha='center',color=INK,weight='bold')
            else:
                ax.text(left[j]+n/2,j,str(n),color='white',weight='bold',ha='center',va='center')
        left+=vals
    ax.set_yticks([0,1],['Négatives','Positives'])
    ax.set(xlim=(0,500),ylim=(-.45,1.85),xlabel='Nombre de demandes',ylabel='Paires')
    ax.legend(ncol=3,loc='upper center')
    return finish(f,'10_decisions','Le taux de comparaison impossible est de 11,6 % pour les positives et de 6,4 % pour les négatives.')


def gallery(df,kind):
    if kind=='errors':
        rows=df[df.outcome.isin(['FP','FN'])]
        title='Les dix erreurs de décision'
        name='09_erreurs'
    else:
        rows=df.set_index('id',drop=False).loc[[1,501] if kind=='correct' else [11,131]]
        title='Deux décisions correctes' if kind=='correct' else 'Deux comparaisons impossibles'
        name='08_correctes' if kind=='correct' else '11_impossibles'
    height=1.6+3.45*(len(rows)//2)
    f=plt.figure(figsize=(12,height),facecolor='white')
    f.text(.04,1-.44/height,title,color=INK,weight='bold',fontsize=18)
    f.text(.04,1-.78/height,'LFW   /   DevTest     •     Images originales   /   Distance cosinus et seuil affichés à six décimales',color=GRAY,fontsize=10)
    for i,r in enumerate(rows.itertuples(index=False)):
        x=.04+(i%2)*.475
        top=1-(1.12+(i//2)*3.45)/height
        col=TEAL if kind=='correct' else RUST
        f.text(x,top,f'Nº {r.id}   ·   {r.outcome}',color=col,weight='bold',fontsize=11)
        for j,k in enumerate((r.a,r.b)):
            ax=f.add_axes([x+j*.159,top-1.93/height,.15,1.8/height])
            with Image.open(v.BASE/k) as im:
                ax.imshow(im)
            ax.axis('off')
        d=f'{r.distance:.6f}' if r.usable else 'indisponible'
        for j,(key,val) in enumerate([('Vérité',r.truth),('Décision',r.decision),('Distance',d),('Seuil',f'{r.threshold:.6f}')]):
            f.text(x+.316,top-(.23+j*.45)/height,key,color=GRAY,fontsize=8)
            f.text(x+.316,top-(.42+j*.45)/height,val,color=INK,weight='bold',fontsize=9)
        import textwrap
        f.text(x,top-2.15/height,textwrap.fill(NOTES[r.id],70),va='top',fontsize=9.5,color=INK)
    return finish(f,name,'Les différences visibles suggèrent des pistes d’analyse. Ces exemples ne démontrent aucune cause individuelle.')
