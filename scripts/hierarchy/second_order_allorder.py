import json,sys,itertools,numpy as np
import second_order_cluster as soc, pair_targets as pt
sd,fd='species_wb97mv_tzvpd_m22i','shell_fits'
cfg=json.load(open(f'{sd}/species.json'))['config']; fits=json.load(open(f'{fd}/shells.json'))['species']
sides={}; rows=[]
for path in sys.argv[2:]:
    z=np.load(path,allow_pickle=True); sym=[str(v) for v in z['symbols']]
    for v in set(sym):
        if v not in sides: sides[v]=pt.load_side(sd,fd,fits,v)
    S=[sides[v] for v in sym]; n=len(sym); off=z['off']
    full,_=soc.additive_drive(cfg,S,z['coords'],(2,None),levels=('classical','additive'))
    pairs={k:np.zeros(off[-1]) for k in full}
    for i,j in itertools.combinations(range(n),2):
        p,po=soc.additive_drive(cfg,[S[i],S[j]],[z['coords'][i],z['coords'][j]],(2,None),levels=('classical','additive'))
        for k in p:
            pairs[k][off[i]:off[i+1]]+=p[k][po[0]:po[1]]; pairs[k][off[j]:off[j+1]]+=p[k][po[1]:po[2]]
    Ki=np.linalg.inv(z['K_on']); w=lambda v: 0.5*float(v@Ki@v)*2625.5
    row={'name':path.split('/')[-1][:-4],'many_body':w(z['d_mb'])}
    for k in full: row[f"{k[0]}/{'all' if k[1] is None else k[1]}"]=w(full[k]-pairs[k]-z['d_mb'])
    rows.append(row); print(row['name'],' '.join(f"{k} {v:.3f}" for k,v in row.items() if k!='name'),flush=True)
    json.dump(rows,open(sys.argv[1],'w'),indent=1)
mb=sum(r['many_body'] for r in rows)
print('unexplained:',{k:round(sum(r[k] for r in rows)/mb,3) for k in rows[0] if k not in('name','many_body')})
