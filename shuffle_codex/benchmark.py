import json,time,argparse
from pathlib import Path
from game import generate
from track import detect
from offline import solve

def test(seed,out,trail):
 out=Path(out)/str(seed); truth=generate(out,seed=seed,trail=trail); t,p=detect(out/'game.mp4'); o,s=solve(p); actual={(e['start'],*sorted((e['src'],e['dst']))) for e in truth['events']}; pred={tuple(e[:3]) for e in s}; return dict(seed=seed,trail=trail,target=t,answer=o.index(t),truth=truth['answer'],actual_swaps=len(actual),detected_swaps=len(pred),matches=len(actual&pred),correct=o.index(t)==truth['answer'])
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seeds',nargs='+',type=int,default=[123,456,789]);a.add_argument('--out',default='benchmark');a.add_argument('--trail',type=float,default=.27);args=a.parse_args();res=[]
 for seed in args.seeds:
  r=test(seed,args.out,args.trail);res.append(r);print(r,flush=True)
  Path(args.out,'results.json').write_text(json.dumps(res,indent=2))
