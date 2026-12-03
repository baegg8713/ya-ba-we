import cv2,numpy as np,sys,json
from pathlib import Path
from scipy.ndimage import maximum_filter
X=np.array([110,305,500,695,890]);Y=400

def detect(video):
 cap=cv2.VideoCapture(str(video)); pts=[]; target=None; n=0
 while True:
  ok,im=cap.read()
  if not ok:break
  if n==0:
   b,g,r=cv2.split(im); yy,xx=np.where((r>200)&(g>130)&(g<230)&(b<70)); target=int(np.argmin(abs(X-np.median(xx))))
  if n>=100:
   # Dark core, excluding translucent trails; distance peaks identify heads.
   mask=(im.min(axis=2)<170).astype('uint8'); d=cv2.distanceTransform(mask,cv2.DIST_L2,5)
   peaks=(d==cv2.dilate(d,np.ones((9,9),np.uint8)))&(d>14)
   yy,xx=np.where(peaks); vals=d[yy,xx]; expected=27*(1+(yy-Y)/850)
   good=abs(vals-expected)<4.5
   p=np.column_stack([xx[good],yy[good],vals[good]])
   out=[]
   for a in p[np.argsort(-p[:,2])]:
    if all(np.linalg.norm(a[:2]-q[:2])>12 for q in out):out.append(a)
   pts.append(np.array(out)[:,:2] if out else np.empty((0,2)))
  n+=1
 cap.release();return target,pts
if __name__=='__main__':
 t,p=detect(sys.argv[1]);print(t,len(p),[a.tolist() for a in p[:8]]);np.savez('/tmp/detect.npz',target=t,points=np.array(p,dtype=object))

def solve(points):
 # Candidate parabolas sampled at each integer frame, no truth input.
 heights=np.arange(-300,301,2); T=len(points); order=list(range(5)); busy=np.zeros(5,int); selected=[]
 avail=[np.ones(len(p),bool) for p in points]
 # Exclude fixed slot centers as positive evidence, retain as occlusion evidence.
 moving=[(np.min(abs(p[:,0,None]-X),axis=1)>7)|(abs(p[:,1]-Y)>7) for p in points]
 for f in range(T-3):
  free=np.where(busy<=f)[0]; best=None
  if len(free)<2:continue
  # Scores of each possible direction, duration, curvature.
  fits={}
  for a in free:
   for b in free:
    if a==b:continue
    candidates=[]
    for dur in range(3,min(13,T-1-f)+1):
     k=np.arange(1,dur); u=k/dur; px=X[a]+(X[b]-X[a])*u; py=Y+4*heights[:,None]*u*(1-u)
     score=np.zeros(len(heights)); hits=np.zeros(len(heights)); err=np.zeros(len(heights))
     for j,frame in enumerate(f+k):
      p=points[frame]; mask=avail[frame]&moving[frame]
      if len(p):
       dist=np.hypot(px[j]-p[:,0],py[:,j,None]-p[:,1]); near=dist.min(axis=1)
       d=dist[:,mask].min(axis=1) if mask.any() else np.full(len(heights),999.)
      else:near=d=np.full(len(heights),999.)
      hit=d<8; hits+=hit; score+=np.where(hit,1.0-.035*d,np.where(near<45,-.05,-.85));err+=np.minimum(d,40)
     idx=np.argmax(score); candidates.append((float(score[idx]),int(hits[idx]),dur,int(heights[idx])))
    if candidates:fits[a,b]=max(candidates)
  for a in free:
   for b in free:
    if a>=b or (a,b) not in fits or (b,a) not in fits:continue
    c,d=fits[a,b],fits[b,a]; val=c[0]+d[0]
    if c[1]<1 or d[1]<1:continue
    if best is None or val>best[0]:best=(val,a,b,c,d)
  if best is None or best[0]<2.2:continue
  val,a,b,c,d=best
  # Require evidence near onset to avoid explaining later events prematurely.
  selected.append((f,int(a),int(b),c,d)); order[a],order[b]=order[b],order[a];busy[b]=f+c[2];busy[a]=f+d[2]
  for s,e,fit in [(a,b,c),(b,a,d)]:
   dur,h=fit[2:];
   for j in range(1,dur):
    u=j/dur;p=points[f+j]; dist=np.hypot(p[:,0]-(X[s]+(X[e]-X[s])*u),p[:,1]-(Y+4*h*u*(1-u)));avail[f+j][dist<9]=False
 return order,selected
