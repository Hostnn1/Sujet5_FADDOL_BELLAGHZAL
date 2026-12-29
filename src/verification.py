"""Inférence CPU à configuration verrouillée, sans dépendance à l’interface."""
import json
import hashlib
from pathlib import Path
from functools import lru_cache
from time import perf_counter_ns as clock
import cv2
import dlib
import numpy as np
from . import vision as v

FILE = v.ROOT/'reports/phase3/seuil_fixe.json'
SHA = '400ede42ae78eac76341e5d32011f746430abd401c8c8156f6486ce2b1368d55'


def locked():
    raw = FILE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise RuntimeError('Configuration de phase 3 modifiée')
    cfg = json.loads(raw)
    if not cfg['locked_for_phase4'] or cfg['method'] != 'cosine':
        raise RuntimeError('Configuration non valide')
    return cfg


@lru_cache(maxsize=1)
def models():
    cfg = locked()
    if dlib.DLIB_USE_CUDA or any(v.digest(p)!=cfg['models_sha256'][p.name] for p in v.MODELS):
        raise RuntimeError('Vérifier le moteur CPU et les poids')
    cv2.setNumThreads(1)
    return (dlib.get_frontal_face_detector(), dlib.shape_predictor(str(v.MODELS[0])),
            dlib.face_recognition_model_v1(str(v.MODELS[1])))


def cosine(a,b):
    x,y = np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
    if x.shape!=(128,) or y.shape!=(128,):
        raise ValueError('Dimension incorrecte')
    norm = np.linalg.norm(x)*np.linalg.norm(y)
    if not np.isfinite(norm) or norm<=0:
        raise ValueError('Vecteur invalide')
    return float(1 - np.sum(x*y)/norm)


def decision(distance,threshold):
    if distance is None or not np.isfinite(distance):
        return 'INCONCLUSIVE'
    return 'MATCH' if distance<=threshold else 'NO MATCH'


_LIVE = object()


def extract(source,times,*,observe=None,cached=_LIVE):
    """Chemin local ou octets encodés. Mesures additionnées pour les deux portraits."""
    detector,predictor,encoder = models()
    start = clock()
    try:
        data = source if isinstance(source,bytes) else Path(source).read_bytes()
        bgr = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR) if data else None
    except (OSError,ValueError,cv2.error):
        bgr = None
    if bgr is None:
        return 'illisible',None
    rgb = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    if observe:
        observe('lecture',rgb)
    t = clock()
    times['lecture_rgb'] += t-start
    boxes = detector(rgb,0)
    if not boxes:
        boxes = detector(rgb,1)
    u = clock()
    times['detection'] += u-t
    if observe:
        observe('detection',list(boxes))
    if len(boxes)!=1:
        return ('multiple' if boxes else 'absent'),None
    shape = predictor(rgb,boxes[0])
    chip = dlib.get_face_chip(rgb,shape,size=150,padding=0.25)
    w = clock()
    times['alignement'] += w-u
    if observe:
        observe('alignement',(shape,chip))
    # Seul le lecteur de démonstration LFW fournit un vecteur déjà extrait.
    if cached is None:
        raise RuntimeError('Vecteur LFW manquant')
    vec = np.asarray(encoder.compute_face_descriptor(chip,0) if cached is _LIVE else cached,dtype='<f4')
    times['extraction'] += clock()-w
    if vec.shape!=(128,) or not np.isfinite(vec).all() or not vec.any():
        return 'invalide',None
    if observe:
        observe('extraction',vec)
    return 'ok',vec


def verify(image_a,image_b,*,observe=None):
    """Comparer deux chemins ou deux contenus JPEG/PNG, sans conserver les portraits."""
    start = clock()
    threshold = locked()['threshold']
    timings = dict.fromkeys(['lecture_rgb','detection','alignement','extraction','distance'],0)
    def trace(index):
        if observe is not None:
            return lambda step, value: observe(index,step,value)
    sa,a = extract(image_a,timings,observe=trace(0))
    sb,b = extract(image_b,timings,observe=trace(1))
    distance = None
    if a is not None and b is not None:
        t = clock()
        distance = cosine(a,b)
        timings['distance'] = clock()-t
    if observe and distance is not None:
        observe(None,'distance',distance)
    result = dict(status_a=sa,status_b=sb,distance=distance,threshold=threshold,
                  decision=decision(distance,threshold))
    if observe:
        observe(None,'decision',result['decision'])
    timings['total_sans_cache'] = clock()-start
    result['ms'] = {k:t/1e6 for k,t in timings.items()}
    return result
