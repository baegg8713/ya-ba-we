import cv2, numpy as np, random, itertools, argparse, json
from pathlib import Path
X=np.array([100,250,400,550,700]); Y=230; FPS=20; N=24; ROUNDS=12

def generate(out,seed):
 r=random.Random(seed); out.mkdir(parents=True,exist_ok=True); order=list(range(5)); target=r.randrange(5); color=tuple(r.randint(0,150) for _ in range(3)); frame=0; truth=[]
 def draw(pos,medal=False):
  nonlocal frame
  im=np.full((420,800,3),255,np.uint8)
  for i,(x,y) in sorted(enumerate(pos),key=lambda p:p[1][1]):
   x,y=round(x),round(y); s=1+(y-Y)/450; rad=round(22*s)
   cv2.circle(im,(x,y),rad,color,-1); cv2.ellipse(im,(x,y+rad), (round(rad*.7),rad),0,0,360,color,-1); cv2.line(im,(x-2,y+rad),(x-round(42*s),y+round(40*s)),color,4)
   if medal and order[i]==target: cv2.circle(im,(x,y-45),13,(0,190,255),-1)
  cv2.imwrite(str(out/f'{frame:04}.png'),im); frame+=1
 for _ in range(100): draw(list(zip(X,[Y]*5)),True)
 for k in range(ROUNDS):
  a,b=sorted(r.sample(range(5),2)); h1=r.randint(45,95); h2=r.randint(45,95); same=r.random()<.3
  for j in range(1,N+1):
   t=j/N; p=list(zip(X,[Y]*5)); p[a]=(X[a]+(X[b]-X[a])*t,Y-4*h1*t*(1-t)); p[b]=(X[b]+(X[a]-X[b])*t,Y+(-1 if same else 1)*4*(h1 if same else h2)*t*(1-t)); draw(p)
  order[a],order[b]=order[b],order[a]; truth.append([a,b])
 return dict(target=target,answer=order.index(target),swaps=truth,frames=frame)

def detect(im):
 mask=np.any(im<245,axis=2).astype('uint8'); n,lab,stats,c=cv2.connectedComponentsWithStats(mask); return [(float(c[i,0]),float(stats[i,1]),int(stats[i,4])) for i in range(1,n) if stats[i,4]>100]

def track(out):
 files=sorted(out.glob('*.png')); im=cv2.imread(str(files[0])); gold=(im[:,:,2]>220)&(im[:,:,1]>100)&(im[:,:,0]<60); _,xx=np.where(gold); target=int(np.argmin(abs(X-xx.mean()))); initial=target; order=list(range(5)); swaps=[]; segment=[]; started=False
 # Detect boundaries from pixel equality to the first unmarked aligned frame geometry.
 # A component's horizontal centroid is offset slightly by the sword.
 def aligned(d): return len(d)==5 and max(abs(np.sort([p[0] for p in d])-X))<9 and max(abs(p[1]-(Y-22)) for p in d)<5
 for f in files[100:]:
  d=detect(cv2.imread(str(f)))
  if not aligned(d): started=True; segment.append(d); continue
  if not started: continue
  segment.append(d); scores=[]
  # Fit candidate exchange using all early/late separated detections; merged blobs are omitted.
  for a,b in itertools.combinations(range(5),2):
   cost=0; count=0
   for j,obs in enumerate(segment,1):
    if len(obs)!=5: continue
    t=j/len(segment); pred=X.astype(float).copy(); pred[a]=X[a]+(X[b]-X[a])*t; pred[b]=X[b]+(X[a]-X[b])*t
    cost+=np.sum((np.sort(pred)-np.sort([p[0]+3 for p in obs]))**2); count+=1
   scores.append((cost/max(count,1),a,b))
  scores.sort(); _,a,b=scores[0]; order[a],order[b]=order[b],order[a]; swaps.append([a,b]); segment=[]; started=False
 return dict(target=initial,answer=order.index(initial),swaps=swaps,unresolved_frames=len(segment))

if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('mode',choices=['generate','track','test']); p.add_argument('--dir',default='frames'); p.add_argument('--seed',type=int,default=42); a=p.parse_args(); out=Path(a.dir)
 if a.mode=='generate': print(json.dumps(generate(out,a.seed)))
 elif a.mode=='track': print(json.dumps(track(out)))
 else:
  truth=generate(out,a.seed); result=track(out); print(json.dumps({'truth':truth,'prediction':result,'correct':truth['answer']==result['answer'],'all_swaps_correct':truth['swaps']==result['swaps']},indent=2))
