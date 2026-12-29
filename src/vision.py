"""Extraction CPU sur les portraits des paires de développement LFW."""
import csv
import hashlib
import os
from pathlib import Path
import random
import time

import cv2
import dlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
BASE = RAW / "lfw-deepfunneled/lfw-deepfunneled"
OUT = ROOT / "reports/phase2"
CACHE = ROOT / "data/cache/lfw.sqlite"
MODELS = [ROOT / "models" / (n + ".dat") for n in
          ("shape_predictor_5_face_landmarks", "dlib_face_recognition_resnet_model_v1")]
SEED = 2026


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def protocols():
    """Relire directement les quatre CSV de paires et dédupliquer les chemins."""
    groups, pairs = {}, []
    for split in ("DevTrain", "DevTest"):
        names = set()
        for prefix in ("match", "mismatch"):
            with (RAW / f"{prefix}pairs{split}.csv").open(newline="") as f:
                reader = csv.reader(f)
                next(reader)
                for row in reader:
                    a, i, *rest = row
                    b, j = (a, rest[0]) if prefix == "match" else rest
                    x, y = [f"{n}/{n}_{int(k):04d}.jpg" for n,k in [(a,i),(b,j)]]
                    assert x != y and (a == b) == (prefix == "match")
                    names.update((x,y))
                    pairs.append((split, prefix, x, y))
        groups[split] = sorted(names)
    assert not set(groups["DevTrain"]).intersection(groups["DevTest"])
    return groups, pairs


def pilot(groups):
    return random.Random(SEED).sample(groups["DevTrain"], 20)


def load():
    global detector, predictor, encoder
    if dlib.DLIB_USE_CUDA:
        raise RuntimeError("dlib CPU requis")
    cv2.setNumThreads(1)
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(str(MODELS[0]))
    encoder = dlib.face_recognition_model_v1(str(MODELS[1]))


def describe(key, visual=False):
    start = time.perf_counter()
    bgr = cv2.imread(str(BASE/key), cv2.IMREAD_COLOR)
    rgb = chip = points = vec = None
    rects, up, status = [], 0, "illisible"
    if bgr is not None:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rects = detector(rgb, 0)
        if not rects:
            up = 1
            rects = detector(rgb, 1)
        status = "multiple" if rects else "absent"
        if len(rects) == 1:
            shape = predictor(rgb, rects[0])
            points = [(p.x, p.y) for p in shape.parts()]
            if len(points) != 5:
                raise ValueError(key)
            # Une seule interpolation pour aligner, rogner et redimensionner.
            chip = dlib.get_face_chip(rgb, shape, size=150, padding=0.25)
            assert chip.shape == (150,150,3) and chip.dtype == np.uint8
            vec = np.asarray(encoder.compute_face_descriptor(chip, 0), dtype="<f4")
            if vec.shape != (128,) or not np.isfinite(vec).all() or not vec.any():
                raise ValueError(key)
            status = "ok"
    elapsed = time.perf_counter() - start
    if visual:
        return rgb, rects, points, chip, vec
    return (key, status, len(rects), up, elapsed, None if vec is None else vec.tobytes())
