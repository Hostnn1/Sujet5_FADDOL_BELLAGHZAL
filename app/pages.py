"""Pages FaceVerify. Les photos ne quittent pas la session locale active."""
import sqlite3
import cv2
import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx
from app import processing as proc, science, ui

PAGES=['Accueil',"Vérification d’identité",'Performances du modèle','Méthodologie']


def clear(page=1,demo=None):
    # Supprimer aussi les fichiers du gestionnaire d’envois en mémoire de Streamlit.
    ctx=get_script_run_ctx()
    if ctx:
        ctx.uploaded_file_mgr.remove_session_files(ctx.session_id)
    revision=st.session_state.get('revision',0)+1
    st.session_state.clear()
    st.session_state.update(page=page,revision=revision,demo=demo)


def navigation():
    current=st.session_state.get('page',0)
    with st.container(key='topbar',horizontal=True,vertical_alignment='center',
                      horizontal_alignment='distribute',gap='small'):
        with st.container(width='content'):
            ui.html(f'<div class="logo">{ui.LOGO}<span>Face<b>Verify</b></span></div>')
        with st.container(horizontal=True,width='content',gap='xsmall'):
            for index,name in enumerate(PAGES):
                st.button(name,key=f'nav{index}',on_click=clear,args=(index,),
                          type='primary' if index==current else 'secondary')
        with st.container(width='content'):
            ui.html('<span class="local"><i class="dot"></i>Traitement local</span>')
    return current


def home(r):
    with st.container(key='hero'):
        ui.html(f'''<div class="hero-text"><div class="eyebrow">{ui.icon('scan',19)} Vision Artificielle</div>
        <h1>Vérification<br>faciale<span>.</span></h1>
        <p>Comparez deux portraits et explorez chaque étape de la reconnaissance faciale, sur votre ordinateur.</p></div>''')
        st.button('Commencer une vérification',type='primary',key='start',icon=':material/arrow_forward:',
                  icon_position='right',on_click=clear,args=(1,))
    ui.heading('Résultats du modèle','Protocole LFW DevTest · 1 000 demandes')
    ui.stats(r)
    ui.heading('Du portrait à la décision')
    ui.pipeline()
    ui.html('<div class="tech"><b>Technologies</b>'+''.join(f'<span class="chip">{word}</span>' for word in
            ['Python 3.11','OpenCV','dlib ResNet','NumPy','Scikit-learn','Streamlit'])+'</div>')


def uploader(side,images=None):
    idx=0 if side=='A' else 1
    key=side+str(st.session_state.get('revision',0))
    label="Photo de référence / Carte d'identité" if not idx else "Selfie"
    with st.container(key='upload'+side):
        ui.html(f'<div class="label-icon">{ui.tile("photo" if not idx else "users",idx)}<h3>{label}</h3></div>')
        if images is not None:
            im=proc.prepare(images[idx])
            ui.html(ui.picture(im,label))
            return im,im
        cam=st.toggle('Autoriser la webcam pour cette photo',key='cam'+key)
        if cam:
            st.caption('Accès local uniquement. Désactivez cette option pour fermer la caméra.')
            file=st.camera_input('Prendre une photo',key='shot'+key,resolution='720p',label_visibility='collapsed')
        else:
            file=st.file_uploader('Importer une photo',type=['jpg','jpeg','png'],max_upload_size=8,
                                  key='file'+key,label_visibility='collapsed')
        # Le widget peut être remplacé ou supprimé sans quitter la page.
        active_id=getattr(file,'file_id',None)
        old=st.session_state.get('active'+side)
        if old and old!=active_id:
            ctx=get_script_run_ctx()
            if ctx and hasattr(ctx.uploaded_file_mgr,'remove_file'):
                ctx.uploaded_file_mgr.remove_file(ctx.session_id,old)
        st.session_state['active'+side]=active_id
        if file is None:
            if not cam:
                ui.html(f'<div class="empty">{ui.icon("scan" if not idx else "users",42)}<span>{"Portrait de référence" if not idx else "Portrait à comparer"}</span></div>')
            return None,None
        try:
            im=proc.prepare(file.getvalue())
            chosen=im
            if not idx and st.toggle('Recadrer manuellement le portrait',key='cut'+key+str(active_id)):
                st.caption('Déplacez les deux extrémités de chaque curseur pour isoler un seul visage.')
                ui.html(ui.picture(im,'Référence complète avant recadrage'))
                x=st.slider('De gauche à droite',0,100,(0,100),format='%d %%',key='x'+key+str(active_id))
                y=st.slider('De haut en bas',0,100,(0,100),format='%d %%',key='y'+key+str(active_id))
                chosen=proc.crop(im,x,y)
            ui.html(ui.picture(chosen,label))
            st.caption(f'{chosen.width} × {chosen.height} px · '+('Sélection utilisée' if chosen is not im else 'Aperçu après orientation'))
            if not cam:
                st.caption('Pour remplacer la photo, déposez-en une autre dans la zone d’importation.')
            return im,chosen
        except ValueError as exc:
            st.error(str(exc))
            return None,None


def verification(r):
    ui.title("Vérification d’identité","Importez deux portraits ou choisissez un exemple du protocole LFW DevTest.",'Comparaison 1 à 1')
    demo=st.session_state.get('demo')
    with st.container(key='examples',horizontal=True,vertical_alignment='center',gap='xsmall'):
        for idx,label in science.DEMOS.items():
            st.button(label,key=f'case{idx}',type='primary' if idx==demo else 'secondary',
                      on_click=clear,args=(1,idx))
    images=None
    if demo and (not science.disponible() or not all(p.is_file() for p in science.v.MODELS)):
        st.info("Les six exemples utilisent LFW en local. Suivez 05_Documentation/Dataset.md pour les préparer.")
        st.button('Importer mes photos',key='personal',on_click=clear)
        return
    if demo:
        row,images=science.demo(demo)
        ref='même personne' if row['positive']=='1' else 'personnes différentes'
        ui.html(f'<div class="spread"><span class="badge">Démonstration LFW DevTest · Paire nº {demo}</span><span>Vérité terrain — {ref}</span></div>')
    else:
        ui.html(f'<div class="label-icon">{ui.icon("lock",17)}<span class="small">Photos traitées en mémoire sur cet ordinateur. Réinitialiser ou changer de page efface la sélection. Limite de 16 mégapixels.</span></div>')
    left,right=st.columns(2,gap='medium')
    with left:
        original_a,a=uploader('A',images)
    with right:
        original_b,b=uploader('B',images)
    with st.container(horizontal=True,vertical_alignment='center'):
        modeles = all(p.is_file() for p in science.v.MODELS)
        if not modeles:
            st.info("Les poids dlib sont requis. Voir 05_Documentation/Installation.md.")
        run=st.button("Vérifier l'identité",key='verify',type='primary',icon=':material/center_focus_strong:',disabled=not modeles or a is None or b is None)
        st.button('Réinitialiser',key='reset',icon=':material/restart_alt:',on_click=clear)
        if demo:
            st.button('Importer mes photos',key='personal',on_click=clear)
    if run:
        progress=st.empty()
        def update(steps):
            progress.html(ui.flow(steps,bool(demo)))
        with st.spinner('Analyse des deux portraits en local…'):
            result,traces=proc.analyze([a,b],update,demo)
        progress.html(ui.flow(result['steps'],bool(demo),True))
        ui.outcome(result)
        if demo:
            st.caption('Exemple LFW DevTest · Détection et alignement sur les images originales. Les vecteurs disponibles sont lus dans le cache local. La décision est calculée à la demande.')
        else:
            st.caption('Durée de vérification mesurée sur CPU, hors préparation des aperçus. Le premier appel comprend le chargement éventuel des modèles.')
        with st.expander('Comprendre le fonctionnement du modèle'):
            for name,im,trace in zip(['Référence','Selfie'],[original_a,original_b],traces):
                ui.visual_trace(name,im,trace)
            st.caption('Les cadres montrent toutes les propositions HOG. Pour une référence recadrée, les repères sont dessinés sur la sélection.')
            st.latex(r'd_C(x,y)=1-\frac{x^\top y}{\lVert x\rVert_2\,\lVert y\rVert_2}')
            st.latex(r'd_C\leq\tau\Rightarrow\text{correspondance}\qquad d_C>\tau\Rightarrow\text{rejet}')
            st.write('Sans deux vecteurs valides, la comparaison est impossible. La distance mesure une dissimilarité et ne représente pas une probabilité de confiance.')


def performance(r):
    ui.title('Performances du modèle','Évaluation indépendante sur 1 000 paires après calibration sur DevTrain.','Protocole LFW DevTest')
    c=r['counts']
    correct=c['tp']+c['tn']
    wrong=c['fp']+c['fn']
    parts=[(correct,'correctes','#087d78'),(wrong,'incorrectes','#c14828'),(c['excluded'],'impossibles','#d49523')]
    bar=''.join(f'<span style="background:{color};width:{100*n/c["initial"]}%"></span>' for n,label,color in parts)
    keys=''.join(f'<span><b style="color:{color}">{n}</b>{label}</span>' for n,label,color in parts)
    ui.html(f'<div class="white"><h3>Répartition des décisions</h3><div class="stacked">{bar}</div><div class="breakdown">{keys}</div></div>')
    ui.heading('Indicateurs du test','LFW DevTest · 910 paires exploitables')
    ui.stats(r,True)
    with st.container(key='chart'):
        ui.heading('Exploration des résultats','LFW DevTest')
        choice=st.selectbox('Graphique scientifique',list(science.CHARTS),key='graph')
        name,note=science.CHARTS[choice]
        st.image(str(science.checked('figures/'+name+'.png')),width='stretch',alt=choice)
        st.write(note)
    with st.expander('Incertitude statistique et temps CPU'):
        st.write('Les intervalles à 95 % proviennent de 10 000 tirages par groupes d’identités. Les paires qui partagent une personne restent ensemble.')
        for metric,label in [('accuracy','Exactitude'),('coverage','Couverture'),('far','FAR'),('frr','FRR')]:
            lo,hi=r['ci95'][metric]
            st.write(f'**{label}** — de {ui.fmt(lo*100)} % à {ui.fmt(hi*100)} %')
        st.write('100 paires chronométrées après 10 échauffements. Modèles chargés et connexion SQLite ouverte.')
        for op,label in [('total_sans_cache','Depuis deux photos'),('total_cache','Depuis deux vecteurs en cache')]:
            ms=r['cpu'][op]
            st.write(f'**{label}** — moyenne {ui.fmt(ms["mean_ms"],3)} ms · médiane {ui.fmt(ms["median_ms"],3)} ms · 95ᵉ percentile {ui.fmt(ms["p95_ms"],3)} ms')


def method(r):
    ui.title('Méthodologie','Les deux photos représentent-elles la même personne ? Le système compare une paire, sans rechercher un nom dans une galerie.','Problématique')
    ui.heading('Architecture du pipeline')
    ui.pipeline()
    parts=[
        ('01 · Données LFW','LFW Deep Funneled contient 13 233 portraits préalignés de 5 749 personnes. Les identités de DevTrain et DevTest sont distinctes.'),
        ('02 · Détection faciale','OpenCV lit et convertit les couleurs en RGB. Le détecteur HOG de dlib analyse les gradients. Une seule relance avec agrandissement est autorisée si aucune boîte n’est trouvée.'),
        ('03 · Cinq repères','Quatre coins des yeux et un point nasal guident la rotation, la translation et la mise à l’échelle. Le visage est recadré à 150 × 150 pixels avec une marge de 0,25.'),
        ('04 · Représentation','Le réseau dlib ResNet préentraîné extrait sur CPU un vecteur de 128 composantes. Les poids restent inchangés. Une détection ambiguë empêche toute décision binaire.'),
        ('05 · Choix de la distance','La distance euclidienne conserve les différences de norme. Le cosinus compare les orientations. Sur DevTrain, le cosinus a produit une erreur de moins sur 2 013 paires complètes.'),
        ('06 · Calibration statistique',f'Les 2 014 seuils candidats par méthode ont été comparés sur DevTrain en maximisant l’exactitude équilibrée. Le seuil cosinus {r["threshold"]} a ensuite été gelé.'),
        ('07 · Évaluation indépendante','Les 1 000 demandes LFW DevTest ont été évaluées sans changer le seuil. Les résultats sur les 910 décisions binaires sont séparés du taux de couverture.'),
        ('08 · Limites et perspectives','LFW ne fournit pas de véritables couples carte et selfie. Les exclusions peuvent favoriser les exemples faciles. Tester des captures réelles avec consentement, puis étudier la vivacité et l’authenticité des documents.')]
    ui.html('<div class="info-grid">'+''.join(f'<div class="white"><h3>{t}</h3><p>{s}</p></div>' for t,s in parts)+'</div>')


def main():
    st.set_page_config(page_title='FaceVerify · EMSI Casablanca',page_icon=str(ui.ASSETS/'logo.svg'),layout='wide',initial_sidebar_state='collapsed')
    ui.style()
    if st.get_option('server.address') not in ('127.0.0.1','localhost','::1'):
        st.error('Lancez FaceVerify sur localhost avec la commande du guide.')
        return
    page=navigation()
    try:
        r=science.results()
        [home,verification,performance,method][page](r)
    except (OSError,RuntimeError,ValueError,KeyError,sqlite3.Error,cv2.error):
        st.error('Analyse interrompue. Vérifiez les fichiers locaux et leur intégrité, puis réinitialisez la sélection.')
        st.button('Réinitialiser la session',on_click=clear)
    ui.footer()
