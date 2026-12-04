import sys, os, glob, csv, re
import numpy as np
sys.path.insert(0, "../tools/mappo"); sys.path.insert(0, ".")
import data as D
from jax_arena import consts as C
KN=C.KINDS; d=sys.argv[1]
rows = {(int(r["seed"]), int(r["round"])): r for r in csv.DictReader(open(os.path.join(d, "arena", "geared.rounds.csv")))}
off=np.zeros((2,4,len(KN)+4)); nd=np.zeros((2,4)); R=0
for f in sorted(glob.glob(os.path.join(d,"exp","exp-*.bin"))):
    seed=int(re.search(r"-(\d+)\.bin",f).group(1))
    for rd in D.parse_file(f):
        if rd["end"] is None: continue
        r=rows.get((seed,rd["round"]))
        if r is None: continue
        R+=1; rs=rd["end"]-float(r["ticks"])
        for (tick,echo,n,chosen,logp,S,c,kind,xb,secs,hh,fl) in rd["D"]:
            x=np.frombuffer(np.ascontiguousarray(xb[chosen]).tobytes(),">f4")[:71]; e=x[14]
            b=3 if not np.isfinite(e) else int(np.searchsorted([5.,30.,60.],e,side="right")); p=int(tick-rs>=900)
            nd[p,b]+=1
            for k in set(int(kk) for kk in kind[:n]):
                if k<len(KN): off[p,b,k]+=1
print(R)
for p in (0,1):
    print("Java","EL"[p],{KN[k]:round(off[p,0,k]/max(nd[p,0],1),2) for k in range(len(KN)) if off[p,0,k]/max(nd[p,0],1)>.02})
