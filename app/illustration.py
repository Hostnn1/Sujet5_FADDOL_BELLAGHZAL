"""Illustration paramétrique de FaceVerify, calculée une fois en mémoire."""
from functools import lru_cache
from io import BytesIO
import numpy as np
from PIL import Image, ImageDraw

@lru_cache(maxsize=1)
def illustration():
    scale=3
    w,h=640,420
    y,x=np.mgrid[0:h*scale,0:w*scale]/scale
    glow=np.exp(-((x-330)/205)**2-((y-215)/210)**2)
    pixel=np.array([15,23,42])+glow[:,:,None]*np.array([4,30,70])
    im=Image.fromarray(pixel.astype('uint8'))
    draw=ImageDraw.Draw(im,'RGBA')
    def line(points,color,width=.5):
        draw.line([(round(a*scale),round(b*scale)) for a,b in points],color,width=max(1,int(width*scale)))
    def dot(a,b,r,c):
        draw.ellipse(((a-r)*scale,(b-r)*scale,(a+r)*scale,(b+r)*scale),fill=c)
    for i in range(18,640,32):
        alpha=int(22*min(1,i/170))
        line([(i,0),(i,h)],(110,167,225,alpha))
        for j in range(18,420,32):
            if i==18: continue
            line([(i-16,j),(i+16,j)],(110,167,225,alpha))
            dot(i,j,.76,(155,201,251,alpha*3))
    for r in (173,192,250):
        draw.arc(((334-r)*scale,(210-r)*scale,(334+r)*scale,(210+r)*scale),0,360,(81,152,239,43),2)
    for i in range(120):
        a=i*np.pi/60
        r=192
        line([(334+j*np.cos(a),210+j*np.sin(a)) for j in (r,r+(7 if i%5==0 else 3))],(95,172,253,80),.7)
    # Relief paramétrique. Coordonnées verticales en pixels.
    def point(u,v):
        t=(v-203)/151
        span=np.interp(v,[52,65,85,110,145,180,218,246,270,306,328,347,354],
                             [7,61,86,99,105,102,98,94,86,71,50,27,3])
        a=u*span
        def gauss(x0,y0,sx,sy):
            return np.exp(-((abs(a)-x0)/sx)**2-((v-y0)/sy)**2)
        z=88*np.sqrt(max(0,1-u*u))*np.sqrt(max(0,1-t*t))
        z+=18*gauss(0,201,14,50)+30*gauss(0,226,16,13)+9*gauss(16,232,8,6)
        z+=11*gauss(50,214,25,26)+10*gauss(40,151,33,10)-13*gauss(41,176,25,15)
        z+=13*gauss(0,265,29,6)+11*gauss(0,278,24,6)+17*gauss(0,316,38,24)
        return 336+a-.34*z,v+.045*z,z
    for i,v in enumerate(np.linspace(53,353,78)):
        row=[]
        for j,u in enumerate(np.linspace(-1,1,57)):
            a,b,z=point(u,v)
            c=(98,183,255,105) if u<.5 else (70,140,255,140)
            if row: line([row[-1],(a,b)],c,.46)
            if i: line([prev[j],(a,b)],(83,160,253,85),.45)
            dot(a,b,.5+.48*z/125,(142,223,255,int(92+max(0,z)*1.13)))
            row.append((a,b))
        prev=row
    # Les courbes des yeux et des lèvres renforcent la lecture de la silhouette.
    for side in [-1,1]:
        for flip in [-1,1]:
            pts=[]
            for t in np.linspace(0,1,23):
                u=side*(.195+t*.435)
                a,b,z=point(u,176+flip*7*np.sin(np.pi*t)-2*t)
                pts.append((a,b))
            line(pts,(159,235,255,185),1)
        line([point(side*(.15+t*.54),156-10*np.sin(t*2.9)+t*1.5)[:2] for t in np.linspace(0,1,30)],(134,203,251,190),1.3)
    line([point(t,270+2*np.cos(t*14))[:2] for t in np.linspace(-.36,.36,25)],(157,230,255,214),1)
    teal=(61,231,211,255)
    for dx in (-1,1):
        for dy in (-1,1):
            a,b=324+132*dx,205+159*dy
            line([(a-25*dx,b),(a,b),(a,b-25*dy)],teal,2.2)
    for py in range(32):
        line([(193,206+py),(455,206+py)],(37,234,203,50-int(1.54*py)),1)
    line([(183,206),(465,206)],teal,1.4)
    dots=[point(u,176)[:2] for u in (-.63,-.195,.195,.63)]+[point(0,226)[:2]]
    for i,j in [(0,1),(1,2),(2,3),(1,4),(2,4)]:
        line([dots[i],dots[j]],(76,246,215,153),.8)
    for a,b in dots:
        for r,c in [(8,(27,222,195,60)),(4,teal),(2,(230,255,250,255))]:
            dot(a,b,r,c)
    for s in (-1,1):
        for i in range(12):
            a=324+s*149
            b=122+15*i
            line([(a,b),(a+s*(11 if i%3==0 else 5),b)],(115,190,245,150),.9)
    for a,b in [(130,111),(483,310),(160,319),(527,102),(98,260)]:
        line([(a-4,b),(a+4,b)],(98,211,232,170),1)
        line([(a,b-4),(a,b+4)],(98,211,232,170),1)
    im=im.resize((1280,840),Image.Resampling.LANCZOS)
    buf = BytesIO()
    im.save(buf, format='PNG', optimize=True)
    return buf.getvalue()
