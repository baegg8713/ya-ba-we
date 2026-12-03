import cv2, numpy as np, random, json, argparse
from pathlib import Path
X=np.array([110,305,500,695,890]); Y=400; W,H=1000,840; FPS=20

def generate(out,seed=42):
 r=random.Random(seed); out=Path(out); out.mkdir(parents=True,exist_ok=True); target=r.randrange(5); order=list(range(5)); active=[]; events=[]; positions=[]; color=tuple(r.randint(15,145) for _ in range(3)); video=cv2.VideoWriter(str(out/'game.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),FPS,(W,H)); assert video.isOpened()
 def draw(p,medal=False):
  im=np.full((H,W,3),255,np.uint8)
  for i,(x,y) in sorted(enumerate(p),key=lambda v:v[1][1]):
   x,y=round(x),round(y); s=1+(y-Y)/850; rad=round(27*s)
   cv2.circle(im,(x,y),rad,color,-1); cv2.ellipse(im,(x,y+rad),(round(rad*.7),rad),0,0,360,color,-1); cv2.line(im,(x-3,y+rad),(x-round(50*s),y+round(46*s)),color,max(2,round(4*s)))
   if medal and i==target: cv2.circle(im,(x,y-55),15,(0,190,255),-1)
  video.write(im)
 for _ in range(100): draw(list(zip(X,[Y]*5)),True)
 # Each departure reserves its destination in the logical permutation immediately.
 # A character that has arrived may depart again while other characters are still moving.
 for f in range(300):
  active=[e for e in active if e['end']>f]; moving={e['id'] for e in active}
  if f<288:
   # Initiate swaps between currently free characters, with independent arrival times.
   for _ in range(2):
    free=[i for i in range(5) if order[i] not in moving]
    if len(free)<2: break
    a,b=r.sample(free,2); ids=[order[a],order[b]]; order[a],order[b]=order[b],order[a]
    sign=r.choice([-1,1]); heights=[sign*r.randint(90,255),r.choice([-1,1])*r.randint(90,255)]
    if r.random()<.22: heights[1]=heights[0]
    for ident,s,d,h in zip(ids,[a,b],[b,a],heights):
     duration=r.randint(5,11); e=dict(id=ident,src=s,dst=d,start=f,end=f+duration,height=h); active.append(e); moving.add(ident); events.append(e)
  p=[(float(X[order.index(i)]),Y) for i in range(5)]
  for e in active:
   t=(f-e['start'])/(e['end']-e['start']); p[e['id']]=(X[e['src']]+(X[e['dst']]-X[e['src']])*t,Y+4*e['height']*t*(1-t))
  positions.append(p); draw(p)
 video.release(); truth=dict(seed=seed,target=target,answer=order.index(target),swaps=len(events)//2,individual_moves=len(events),frames=400,movement_frames=300,events=events); (out/'truth.json').write_text(json.dumps(truth,indent=2)); return truth
if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('--out',default='output'); p.add_argument('--seed',type=int,default=42); a=p.parse_args(); t=generate(a.out,a.seed); print({k:v for k,v in t.items() if k!='events'})
