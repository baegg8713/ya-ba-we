import argparse, json, random
from pathlib import Path
import cv2
import numpy as np

W,H,FPS=1000,840,20
X=[110,305,500,695,890]; Y=400
DEFAULT_SWAPS = 26
MIN_HEIGHT = round(0.5 * (X[1] - X[0]))

def generate(out='output',seed=42,swaps=DEFAULT_SWAPS,trail=.18,save_frames=False):
    r=random.Random(seed); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    if save_frames: (out/'frames').mkdir(exist_ok=True)
    target=r.randrange(5); order=list(range(5)); active=[]; events=[]; history=[]; count=0; frame=0; max_active=0
    color=tuple(r.randint(15,145) for _ in range(3))
    video=cv2.VideoWriter(str(out/'game.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),FPS,(W,H))
    if not video.isOpened(): raise RuntimeError('Cannot open video writer')
    def sprite(im,x,y):
        x,y=round(x),round(y); s=1+(y-Y)/850; rad=round(27*s)
        cv2.circle(im,(x,y),rad,color,-1); cv2.ellipse(im,(x,y+rad),(round(rad*.7),rad),0,0,360,color,-1); cv2.line(im,(x-3,y+rad),(x-round(50*s),y+round(46*s)),color,max(2,round(4*s)))
    def draw(p,medal=False):
        nonlocal frame
        im=np.full((H,W,3),255,np.uint8)
        for lag,alpha in [(2,trail*.45),(1,trail)]:
            if len(history)<lag or alpha<=0: continue
            for i,(x,y) in enumerate(history[-lag]):
                if np.hypot(x-p[i][0],y-p[i][1])<2: continue
                # Local ROI keeps blending inexpensive and leaves stationary sprites clean.
                x0=max(0,round(x)-110); x1=min(W,round(x)+80); y0=max(0,round(y)-80); y1=min(H,round(y)+130)
                roi=im[y0:y1,x0:x1]; layer=roi.copy()
                xx,yy=round(x)-x0,round(y)-y0; s=1+(y-Y)/850; rad=round(27*s)
                cv2.circle(layer,(xx,yy),rad,color,-1); cv2.ellipse(layer,(xx,yy+rad),(round(rad*.7),rad),0,0,360,color,-1); cv2.line(layer,(xx-3,yy+rad),(xx-round(50*s),yy+round(46*s)),color,max(2,round(4*s)))
                cv2.addWeighted(layer,alpha,roi,1-alpha,0,roi)
        for i,(x,y) in sorted(enumerate(p),key=lambda v:v[1][1]):
            sprite(im,x,y)
            if medal and i==target: cv2.circle(im,(round(x),round(y)-55),15,(0,190,255),-1)
        video.write(im)
        if save_frames: cv2.imwrite(str(out/'frames'/f'{frame:04d}.png'),im)
        frame+=1; history.append(p); history[:]=history[-2:]
    for _ in range(100): draw(list(zip(X,[Y]*5)),True)
    # Spread the swaps across the same 15-second movement phase.
    schedule=[round(i*278/max(1,swaps-1)) for i in range(swaps)]
    for f in range(300):
        active=[e for e in active if e['end']>f]; moving={e['id'] for e in active}
        if count<swaps and f>=schedule[count] and len(active)<=2 and f<=286:
            free=[i for i in range(5) if order[i] not in moving]
            a,b=r.sample(free,2)
            if count==0: a,b=0,4
            if count==1 and 2 in free and 3 in free: a,b=2,3
            ids=[order[a],order[b]]; order[a],order[b]=order[b],order[a]
            for j,(ident,s,d) in enumerate(zip(ids,[a,b],[b,a])):
                height=r.choice([-1,1])*r.randint(MIN_HEIGHT,290)
                duration=r.choice([3,4,5,6,7,8,9,10,12,13])
                if count==0: height=[-MIN_HEIGHT,MIN_HEIGHT][j]; duration=[3,4][j]
                if count==1: height=[-285,270][j]; duration=[13,10][j]
                e=dict(id=ident,src=s,dst=d,start=f,end=f+duration,height=height); active.append(e); events.append(e)
            count+=1
        max_active=max(max_active,len(active)); p=[(float(X[order.index(i)]),Y) for i in range(5)]
        for e in active:
            t=(f-e['start'])/(e['end']-e['start']); p[e['id']]=(X[e['src']]+(X[e['dst']]-X[e['src']])*t,Y+4*e['height']*t*(1-t))
        draw(p)
    video.release(); truth=dict(seed=seed,target=target,answer=order.index(target),swaps=count,individual_moves=len(events),frames=frame,movement_frames=300,max_active=max_active,trail=trail,events=events)
    (out/'truth.json').write_text(json.dumps(truth,indent=2)); return truth

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='output'); p.add_argument('--seed',type=int,default=42); p.add_argument('--swaps',type=int,default=DEFAULT_SWAPS); p.add_argument('--trail',type=float,default=.18); p.add_argument('--frames',action='store_true'); a=p.parse_args()
    if not 1<=a.swaps<=100 or not 0<=a.trail<=1: p.error('swaps: 1-100; trail: 0-1')
    t=generate(a.out,a.seed,a.swaps,a.trail,a.frames); print({k:v for k,v in t.items() if k!='events'})
