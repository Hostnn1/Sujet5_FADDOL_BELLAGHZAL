"""Préparation volatile des photos et suivi du pipeline effectivement exécuté."""
from io import BytesIO
from time import perf_counter
from PIL import Image,ImageOps,UnidentifiedImageError
import numpy as np
from src import verification as vf
from app import science

MAX_BYTES=8*1024*1024
MAX_PIXELS=16_000_000


def prepare(data):
    if len(data)>MAX_BYTES:
        raise ValueError('Le fichier dépasse 8 Mo.')
    try:
        with Image.open(BytesIO(data)) as im:
            if im.format not in ('JPEG','PNG') or getattr(im,'is_animated',False):
                raise ValueError('Choisissez une image JPEG ou PNG fixe.')
            if im.width*im.height>MAX_PIXELS or max(im.size)>8192:
                raise ValueError('L’image dépasse 16 mégapixels ou 8 192 px de côté.')
            im.load()
            im=ImageOps.exif_transpose(im).convert('RGB')
            im.info.clear()
            im.thumbnail((1600,1600),Image.Resampling.LANCZOS)
            return im
    except (UnidentifiedImageError,Image.DecompressionBombError,OSError,SyntaxError,OverflowError,TypeError) as exc:
        raise ValueError('Fichier illisible. Choisissez une photo JPG, JPEG ou PNG valide.') from exc


def crop(im,x,y):
    left,right=[round(im.width*q/100) for q in x]
    top,bottom=[round(im.height*q/100) for q in y]
    if right-left<40 or bottom-top<40:
        raise ValueError('Agrandissez la sélection à au moins 40 × 40 px.')
    return im.crop((left,top,right,bottom))


def encode(im):
    buf=BytesIO()
    im.save(buf,format='PNG')
    return buf.getvalue()


def analyze(images,update=None,demo_id=None):
    """Pipeline personnel via verify, ou mêmes étapes avec vecteurs LFW déjà enregistrés."""
    traces=[{},{}]
    steps={}
    ui_time=0.0
    def observe(index,step,value):
        nonlocal ui_time
        if index is not None:
            traces[index][step]=value
        steps[step]=steps.get(step,0)+1
        if update:
            start=perf_counter()
            update(steps.copy())
            ui_time+=perf_counter()-start

    if demo_id is None:
        data=[encode(im) for im in images]
        start=perf_counter()
        result=vf.verify(*data,observe=observe)
    else:
        row,data=science.demo(demo_id)
        start=perf_counter()
        vectors=science.cached_vectors(row)
        t=vf.locked()['threshold']
        pairs=[]
        for i,payload in enumerate(data):
            times=dict.fromkeys(['lecture_rgb','detection','alignement','extraction'],0)
            status,z=vf.extract(payload,times,observe=lambda s,x:observe(i,s,x),cached=vectors[i])
            if status!=row['status_'+'ab'[i]]:
                raise RuntimeError('Détection différente du protocole')
            pairs.append((status,z))
        (sa,a),(sb,b)=pairs
        dist=None
        if a is not None and b is not None:
            dist=vf.cosine(a,b)
            observe(None,'distance',dist)
        result=dict(status_a=sa,status_b=sb,threshold=t,distance=dist,decision=vf.decision(dist,t))
        observe(None,'decision',result['decision'])
    result['duration']=1000*(perf_counter()-start-ui_time)
    result['faces']=[len(item.get('detection',[])) for item in traces]
    result['steps']=steps
    return result,traces
