import numpy as np,cv2,json,sys,time
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
from track import detect,X,Y

def solve(p):
 T=len(p); H=np.arange(-300,301,2); candidates=[]; stationary=np.zeros((T,5),bool); offsets=np.r_[0,np.cumsum([len(a) for a in p])]; moving=[]
 for f,a in enumerate(p):
  dist=np.hypot(a[:,0,None]-X,a[:,1,None]-Y);stationary[f]=(dist<8).any(axis=0);moving.append(dist.min(axis=1)>8)
 for f in range(T-3):
  # An event leaves a slot vacant on the following frame.
  free=np.arange(5)
  if sum(~stationary[f+1])<1:continue
  if len(free)<2:continue
  fits={}
  for a in free:
   for b in free:
    if a==b:continue
    opts=[]
    for d in range(3,min(13,T-1-f)+1):
     
     u=np.arange(1,d)/d; xx=X[a]+(X[b]-X[a])*u; yy=Y+4*H[:,None]*u*(1-u); score=np.zeros(len(H)); ids=[]
     for j in range(d-1):
      fr=f+j+1; q=p[fr]; dist=np.hypot(xx[j]-q[:,0],yy[:,j,None]-q[:,1]); near=dist.min(axis=1) if len(q) else np.full(len(H),999.); mask=moving[fr]
      dm=dist[:,mask].min(axis=1) if mask.any() else np.full(len(H),999.)
      score+=np.where(dm<8,1-.025*dm,np.where(near<45,-.02,-.9))
      ids.append((fr,dist,mask))
     # Destination should be vacant before arrival, except transient crossing.
     score+=np.sum(~stationary[f+1:f+d,b])*.35-np.sum(stationary[f+1:f+d,b])*1.15
     score-=0.8*(not stationary[f,a])+0.8*(not stationary[f+d,b])
     ix=score.argmax(); claims=[]
     for fr,dist,mask in ids:
      claims.extend((offsets[fr]+np.where((dist[ix]<8)&mask)[0]).tolist())
     opts.append((float(score[ix]),d,int(H[ix]),claims))
    fits[a,b]=sorted(opts,reverse=True)[:3]
  for a in free:
   for b in free:
    if a>=b:continue
    for c in fits[a,b]:
     for d in fits[b,a]:
      value=c[0]+d[0]-2.0
      if value<2:continue
      if len(c[3])+len(d[3])<2:continue
      # Slots reserved from departure until arrival, even if occluded.
      resources=[T*5+i for i in set(c[3]+d[3])]+[k*5+b for k in range(f,f+c[1])]+[k*5+a for k in range(f,f+d[1])]
      candidates.append((value,f,int(a),int(b),c,d,resources))
 print('candidates',len(candidates),flush=True)
 rr=[];cc=[]
 for i,c in enumerate(candidates):
  for r in set(c[-1]):rr.append(r);cc.append(i)
 A=coo_matrix((np.ones(len(rr)),(rr,cc)),shape=(T*5+offsets[-1],len(candidates))).tocsc()
 result=milp(-np.array([c[0] for c in candidates]),integrality=np.ones(len(candidates)),bounds=Bounds(0,1),constraints=LinearConstraint(A,0,1),options={'time_limit':10})
 selected=sorted([c for c,v in zip(candidates,result.x) if v>.5],key=lambda c:c[1]);order=list(range(5))
 for _,f,a,b,*_ in selected:order[a],order[b]=order[b],order[a]
 return order,[(f,a,b,c[:3],d[:3]) for _,f,a,b,c,d,_ in selected]
if __name__=='__main__':
 t,p=detect(sys.argv[1]);o,s=solve(p);print(json.dumps({'target':t,'answer':o.index(t),'events':s},default=lambda x:int(x)))
