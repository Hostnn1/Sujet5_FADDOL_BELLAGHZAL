"""Composants de présentation communs et illustrations locales."""
import base64
from app.illustration import illustration
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import streamlit as st

ASSETS=Path(__file__).resolve().parent/'assets'
LOGO=(ASSETS/'logo.svg').read_text(encoding='utf-8')
ICONS={
    'scan':'M3 8V5Q3 3 5 3H8M16 3H19Q21 3 21 5V8M3 16V19Q3 21 5 21H8M16 21H19Q21 21 21 19V16M8 10V11M16 10V11M9 15Q12 18 15 15M12 9V13H11',
    'lock':'M6 10H18Q20 10 20 12V19Q20 21 18 21H6Q4 21 4 19V12Q4 10 6 10M8 10V7A4 4 0 0 1 16 7V10M12 14V17',
    'target':'M21 12A9 9 0 1 1 12 3M17 12A5 5 0 1 1 12 7M12 12L21 3M17 3H21V7',
    'cover':'M21 12A9 9 0 1 1 12 3V12ZM15 3A9 9 0 0 1 21 9H15Z',
    'curve':'M3 3V21H21M6 17Q7 6 18 5M7 17L8 16M12 12L13 11M17 7L18 6',
    'time':'M20 14A8 8 0 1 1 4 14A8 8 0 0 1 20 14M9 2H15M12 6V2M12 14L15 10M18 8L20 6',
    'photo':'M3 7Q3 5 5 5H19Q21 5 21 7V17Q21 19 19 19H5Q3 19 3 17ZM4 17L10 11L14 15L17 12L21 16M16 8A1 1 0 1 0 16 10A1 1 0 1 0 16 8',
    'align':'M3 7V3H7M17 3H21V7M3 17V21H7M17 21H21V17M6 9L12 15L18 9ZM6 8V10M18 8V10M12 14V16',
    'vector':'M3 11V14M7 5V18M11 2V22M15 7V16M19 4V20M23 10V14',
    'check':'M12 2L21 6V12Q21 18 12 22Q3 18 3 12V6ZM8 12L11 15L16 9',
    'data':'M4 6A8 3 0 1 0 20 6A8 3 0 1 0 4 6M4 6V18A8 3 0 1 0 20 18V6M4 12A8 3 0 1 0 20 12',
    'info':'M22 12A10 10 0 1 1 2 12A10 10 0 1 1 22 12M12 11V17M12 7V7.5',
    'yes':'M21 12A9 9 0 1 1 3 12A9 9 0 1 1 21 12M8 12L11 15L16 9',
    'no':'M21 12A9 9 0 1 1 3 12A9 9 0 1 1 21 12M9 9L15 15M9 15L15 9',
    'users':'M16 8A4 4 0 1 1 8 8A4 4 0 1 1 16 8M4 20Q4 14 12 14Q20 14 20 20',
}


def icon(key,size=20):
    return f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="{ICONS[key]}"/></svg>'


def html(content):
    st.html(f'<div class="fv">{content}</div>')


def style():
    art=base64.b64encode(illustration()).decode()
    st.html('<style>'+(ASSETS/'style.css').read_text(encoding='utf-8').replace('ARTWORK',art)+'</style>')


def fmt(x,n=2):
    return f'{float(x):.{n}f}'.replace('.',',')


def title(label,description,tag):
    html(f'<div class="kicker">{tag}</div><h1>{label}</h1><p>{description}</p>')


def heading(text,source=''):
    html(f'<div class="section-line"><h2>{text}</h2><span class="source">{icon("data",16) if source else ""}{source}</span></div>')


def tile(name,idx=0):
    return f'<span class="tile {"mint" if idx%2 else ""}">{icon(name)}</span>'


def stats(r,full=False):
    m=r['metrics']
    ms=float(r['cpu']['total_sans_cache']['mean_ms'])
    cards=[('target','Exactitude',fmt(m['accuracy']*100)+' %','900 bonnes décisions sur 910 paires exploitables.'),
           ('cover','Couverture',fmt(m['coverage']*100)+' %','910 comparaisons possibles sur 1 000 demandes.'),
           ('curve','ROC-AUC',fmt(m['auc'],6),'Capacité à classer une paire positive devant une négative.'),
           ('time','Temps moyen',fmt(ms,3)+' ms','Vérification CPU de deux images, sans cache.')]
    if full:
        for sym,name,field,note in [
            ('target','Exactitude équilibrée','balanced_accuracy','Moyenne de la sensibilité et de la spécificité.'),
            ('check','Précision','precision','Part des correspondances acceptées à juste titre.'),
            ('scan','Rappel','recall','Part des paires positives correctement acceptées.'),
            ('vector','Score F1','f1','Moyenne harmonique de la précision et du rappel.'),
            ('no','FAR','far','Fausses acceptations parmi les paires négatives.'),
            ('no','FRR','frr','Faux rejets parmi les paires positives.'),
            ('yes','Spécificité','specificity','Part des paires négatives correctement rejetées.'),
            ('cover','Réussite globale','correct_all','Décisions correctes sur les 1 000 demandes, exclusions comprises.')]:
            cards.append((sym,name,fmt(m[field]*100)+' %',note))
    html('<div class="grid4">'+''.join(
        f'<div class="stat"><div class="stat-head">{tile(sym,i)}{label}</div><div class="value">{val}</div><small>{note}</small></div>'
        for i,(sym,label,val,note) in enumerate(cards))+'</div>')


def pipeline():
    stages=[('photo','Lecture','OpenCV · RGB'),('scan','Détection','HOG · dlib'),
            ('align','Alignement','5 points · 150 × 150'),('vector','Extraction','ResNet · 128 valeurs'),
            ('check','Décision','Distance cosinus')]
    html('<div class="white process">'+''.join(
        f'<div class="stage">{tile(sym,i)}<span class="num">0{i+1}</span><strong>{title}</strong><small>{sub}</small></div>'
        for i,(sym,title,sub) in enumerate(stages))+'</div>')


def footer():
    html(f'''<div class="notice">{icon("info",18)}<span>Prototype académique de vérification faciale. Ce système ne contrôle ni l'authenticité du document ni la présence physique de l'utilisateur.</span></div>
    <div class="spread footerline"><b>Walid Faddol · Imane Bellghzal · Encadrement par Pr. Houda Orchi</b><span>EMSI Casablanca · 5ᵉ année IA &amp; Data · Vision Artificielle · 2026–2027</span></div>''')


def picture(im,alt,css='preview'):
    copy=im.copy()
    copy.thumbnail((880,640))
    data=BytesIO()
    copy.save(data,'JPEG',quality=90)
    encoded=base64.b64encode(data.getvalue()).decode()
    return f'<img class="{css}" src="data:image/jpeg;base64,{encoded}" alt="{alt}">'


def flow(steps,demo=False,done=False):
    names={'lecture':'Chargement','detection':'Détection faciale','alignement':'Alignement',
           'extraction':'Lecture du cache' if demo else 'Extraction des vecteurs','distance':'Distance cosinus','decision':'Décision'}
    tags=[]
    for i,(k,title) in enumerate(names.items(),1):
        n=steps.get(k,0)
        style='done' if n else ('skip' if done else '')
        end=f' · {n}/2' if i<5 and n else (' · sans objet' if done and not n else '')
        tags.append(f'<span class="{style}">{i}. {title}{end}</span>')
    return '<div class="fv flow">'+''.join(tags)+'</div>'


def outcome(r):
    label,symbol,tone,bg,edge={
        'MATCH':('Correspondance détectée','yes','#047857','#edfbf5','#a7e5ca'),
        'NO MATCH':('Non-correspondance','no','#b42332','#fff3f3','#f5bcc0'),
        'INCONCLUSIVE':('Comparaison impossible','info','#a54c09','#fff8eb','#f5d18c')
    }[r['decision']]
    d,t=r['distance'],r['threshold']
    a,b=r['faces']
    gauge=''
    if d is None:
        notes={'multiple':'plusieurs visages possibles, isolez un seul portrait','absent':'aucune détection, essayez un portrait frontal mieux éclairé','illisible':'image illisible','invalide':'vecteur non exploitable'}
        detail=' · '.join(f'{name} — {notes[status]}' for name,status in [('Référence',r['status_a']),('Selfie',r['status_b'])] if status!='ok')
    else:
        detail='La distance est inférieure ou égale au seuil fixé sur DevTrain.' if d<=t else 'La distance dépasse le seuil fixé sur DevTrain.'
        limit=max(.2,1.12*d)
        gauge=f'''<div class="gauge"><i style="width:{100*t/limit}%"></i><b style="left:{100*d/limit}%"></b></div>
        <div class="spread small"><span>0 · Plus proches</span><span>● Distance observée &nbsp; | &nbsp; Frontière du seuil</span><span>{fmt(limit,3)} · Plus éloignés</span></div>'''
    html(f'''<div class="result" style="--tone:{tone};--edge:{edge};--tint:{bg}">
        <h2>{icon(symbol,27)}{label}</h2><p>{detail}</p>
        <div class="result-grid"><div><small class="small">Distance cosinus</small><b>{fmt(d,8) if d is not None else "Indisponible"}</b></div>
        <div><small class="small">Seuil fixe</small><b>{t}</b></div>
        <div><small class="small">Temps de traitement</small><b>{fmt(r["duration"])} ms</b></div>
        <div><small class="small">Visages détectés</small><b>{a} réf. · {b} selfie</b></div></div>{gauge}</div>''')


def visual_trace(name,original,trace):
    rgb=Image.fromarray(trace['lecture'])
    boxes=rgb.copy()
    pen=ImageDraw.Draw(boxes)
    w=max(2,round(max(rgb.size)/140))
    for b in trace['detection']:
        pen.rectangle([b.left(),b.top(),b.right(),b.bottom()],outline='#24f7c9',width=w)
    items=[('Originale',original),('Détection',boxes)]
    if 'alignement' in trace:
        shape,chip=trace['alignement']
        points=rgb.copy()
        pen=ImageDraw.Draw(points)
        for p in shape.parts():
            pen.ellipse([p.x-2*w,p.y-2*w,p.x+2*w,p.y+2*w],fill='#ffea68',outline='#0f172a',width=max(1,w//2))
        items.extend([('Cinq repères',points),('Visage aligné · 150 × 150',Image.fromarray(chip))])
    html(f'<h3>{name}</h3><div class="proof">'+''.join('<div>'+picture(im,lab,'')+f'<small>{lab}</small></div>' for lab,im in items)+'</div>')
    if 'extraction' in trace:
        z=trace['extraction']
        bound=float(np.abs(z).max())
        bars=''
        for num,x in enumerate(z,1):
            height=48*abs(float(x))/bound
            bars+=f'<i title="{num} · {fmt(x,6)}"><em style="height:{height}%;{"bottom:50%" if x>=0 else "top:50%;background:#0d9488"}"></em></i>'
        html(f'<div class="bars">{bars}</div><small class="small">Vecteur de 128 composantes · bleu positif, turquoise négatif · échelle ±{fmt(bound,3)}</small>')
    else:
        st.caption('Sans détection unique, aucun visage n’est aligné et aucun vecteur n’est utilisé.')
