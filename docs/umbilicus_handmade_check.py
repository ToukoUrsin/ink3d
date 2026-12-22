"""Distance of our two CT-only umbilicus estimates (data/umb/estimated_core, data/umb/estimated) to hand-made axes.

  python docs/umbilicus_handmade_check.py HAND_DIR REPO PHerc0191 PHerc0257 PHerc0268 PHerc1218 PHerc1447 PHerc1545

HAND_DIR holds <scroll>.json files, the <scroll>_umbilicus.json of github.com/AlexeyDrobkovStrikesBack/herculaneum-umbilici
(MIT; not shipped here), and optionally PHerc1218_dopico.json (Iyan Dopico's axis, as collected in the Hugging Face dataset
SharpMeow/vesuvius-center-lines). Slices every 128 level-0 z where all three axes have points; median distance in mm, over
all of them and over those in the reserved third. Result of 22.12.2026: docs/umbilicus_handmade.txt.
"""
import json,sys,os
import numpy as np
hand,repo=sys.argv[1],sys.argv[2]
def load(p):
    j=json.load(open(p))
    a=np.array(j['points'],float)[:,:3] if 'points' in j else np.array([[c['z'],c['y'],c['x']] for c in j['control_points']],float); a=a[np.argsort(a[:,0])]
    return a,j
res=json.load(open(os.path.join(repo,'ink3d/reserved.json')))
man=json.load(open(os.path.join(repo,'data/reserved_manifest.json')))
zr={}
def walk(o):
    if isinstance(o,dict):
        n=o.get('scroll') or o.get('name')
        if n and 'zroi' in o: zr[n]=o['zroi']
        for k,v in o.items():
            if isinstance(v,dict) and 'zroi' in v: zr[k]=v['zroi']
            walk(v)
    elif isinstance(o,list):
        for v in o: walk(v)
walk(man)
S=sys.argv[3:]
out=[]
for s in S:
    um=8.64 if s in('PHerc0268','PHerc1218','PHerc1447') else 9.362
    c,jc=load(f'{repo}/data/umb/estimated_core/{s}.json'); l,_=load(f'{repo}/data/umb/estimated/{s}.json')
    for tag in ('','_dopico'):
        p=f'{hand}/{s}{tag}.json'
        if not os.path.exists(p): continue
        try: h,jh=load(p)
        except Exception as e: print(s,tag,'unreadable',e); continue
        lo=max(h[0,0],c[0,0],l[0,0]); hi=min(h[-1,0],c[-1,0],l[-1,0])
        def d(a,z): return np.hypot(np.interp(z,a[:,0],a[:,1])-np.interp(z,h[:,0],h[:,1]),np.interp(z,a[:,0],a[:,2])-np.interp(z,h[:,0],h[:,2]))*um/1000
        z=np.arange(np.ceil(lo/128)*128,hi+1,128)
        zz=zr.get(s); r=z[z>=zz[0]] if zz else z[:0]
        row=[s+tag,len(z),float(np.median(d(c,z))),float(np.median(d(l,z)))]
        row+= [len(r)]+([float(np.median(d(c,r))),float(np.median(d(l,r)))] if len(r) else [None,None])
        out.append(row)
        print(s+tag,'src',(jh.get('metadata') or {}).get('source_volume'),'z',lo,hi,'n',len(z),'| core %.2f mm legacy %.2f mm'%tuple(row[2:4]),'| reserved n',row[4],'core/legacy',row[5:])
m=[r for r in out if '_' not in r[0]]
print('core closer than legacy on',sum(r[2]<r[3] for r in m),'of',len(m),'; median over scrolls core %.2f legacy %.2f mm'%(np.median([r[2] for r in m]),np.median([r[3] for r in m])))
m=[r for r in m if r[4]]
print('reserved only: core closer on',sum(r[5]<r[6] for r in m),'of',len(m),'; median core %.2f legacy %.2f mm'%(np.median([r[5] for r in m]),np.median([r[6] for r in m])))
