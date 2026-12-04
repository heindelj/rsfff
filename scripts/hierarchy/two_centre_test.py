#!/usr/bin/env python3
"""Diagnostic of the two-centre block <P_b | V_b | i_a> of the all-order model on stored pairs: closed form against exact
integrals, for the occupied rows (kinetic form) and the target rows (image form), with a few alternative forms.

    python two_centre_test.py runs/pairs/NaCl_2.40.npz [more]
"""
import json,os,sys,numpy as np
import allorder_blocks as ab, m4f_allorder as ao, pair_targets as pt, exchange_terms as et, slater_kernels as sk, hierarchy as hy, site_drive as sd
KJ,BOHR=hy.KJ,pt.BOHR
sdn,fd='species_wb97mv_tzvpd_m22i','shell_fits'
cfg=json.load(open(f'{sdn}/species.json'))['config']; fits=json.load(open(f'{fd}/shells.json'))['species']; species=sk.load(f'{fd}/shells.json')
sides={}
for path in sys.argv[1:]:
    z=np.load(path,allow_pickle=True); name=os.path.basename(path)[:-4]; syms=name.rsplit('_',1)[0]
    a=next(s for s in sorted(fits,key=len,reverse=True) if syms.startswith(s)); b=syms[len(a):]
    for s in (a,b):
        if s not in sides: sides[s]=pt.load_side(sdn,fd,fits,s); et.monomer_matrices(cfg,sides[s])
    A,B=sides[a],(dict(sides[b]) if a==b else sides[b]); R=float(z['R'])
    p=ao.build(cfg,sides,species,[a,b],[(0,0,0),(0,0,R*BOHR)]); x=ab.exact_blocks(cfg,A,B,R)
    # AO-basis image form with exact integrals: <P_b|V_b|i_a> ~ (S_bb^-1 Vadd_b Phi_b)^T S_ba C_a
    fp=pt.frozen_pair(cfg,A,B,R); eng,mol,C0,Tall,sl,occ_frag=fp['eng'],fp['mol'],fp['C0'],fp['Tall'],fp['slices'],fp['occ_frag']
    S=eng.S; kin=mol.intor('int1e_kin'); X2=(A,B)
    t_frag=np.concatenate([[k]*X['sp']['targets'].shape[1] for k,X in enumerate(X2)])
    img_O=np.zeros_like(x['W_O']['two']); img_T=np.zeros_like(x['W_T']['two']); kin_O=np.zeros_like(img_O); kin_T=np.zeros_like(img_T); kin_Ts=np.zeros_like(img_T)
    for k in range(2):
        o=1-k; m=X2[k]['mono']; s0,s1=sl[k]; Sba=S[s0:s1,:]
        ck,co=occ_frag==k,occ_frag==o; tk=t_frag==k
        imgc=np.linalg.solve(m['S'],m['Vadd']@X2[k]['sp']['C_occ'])      # V_b l_b in b's AOs
        imgt=np.linalg.solve(m['S'],m['Vadd']@X2[k]['sp']['targets'])
        img_O[np.ix_(ck,co)]=imgc.T@Sba@C0[:,co]; img_T[np.ix_(tk,co)]=imgt.T@Sba@C0[:,co]
        # kinetic form with exact integrals and exact vxc (no site-basis RI): eps S - T - <l|vxc_b|i>
        vxc=np.zeros((mol.nao,mol.nao)); vxc[s0:s1,s0:s1]=m['F']-m['kin']-m['Vadd']
        Tk=Tall[:,tk]; tg=X2[k]['sp']['targets']
        imgF=np.linalg.solve(m['S'],(m['F']-(m['F']-m['kin']-m['Vadd']))@tg)   # (T + Vadd) t in b's AOs
        kin_T[np.ix_(tk,co)]=imgF.T@Sba@C0[:,co]-Tk.T@kin@C0[:,co]
        # site-basis version: F t expanded in b's site functions (target-target block), vxc through the site basis
        Phi=np.concatenate([X2[k]['sp']['C_occ'],tg],axis=1); st=sd.site_matrices(cfg,X2[k]); no=st['nocc']
        Fs=Phi.T@m['F']@Phi; Sps=np.zeros((mol.nao,Phi.shape[1])); Sps[s0:s1]=Phi
        SPa=Sps.T@S@C0[:,co]
        kin_Ts[np.ix_(tk,co)]=Fs[no:,:]@SPa-Tk.T@kin@C0[:,co]-st['vxc'][no:,:]@SPa
        Ck=C0[:,ck]; kin_O[np.ix_(ck,co)]=m['eps'][:,None]*(Ck.T@S@C0[:,co])-Ck.T@kin@C0[:,co]-Ck.T@vxc@C0[:,co]
    K4=z['K_on']+z['T']+z['G']; Ki=np.linalg.inv(z['K_on']); w=lambda v: float(np.sqrt(v@Ki@v))
    def run(WO2,WT2):
        WO=sum(p['W_O'][k] for k in p['W_O'] if k!='two')+WO2; WT=sum(p['W_T'][k] for k in p['W_T'] if k!='two')+WT2
        d=np.concatenate(ao.solve(p,WO,WT)); return '%.2f (%.2f)'%(pt.solve(K4,d)*KJ, w(d-z['d'])/w(z['d_x']))
    P,Xx=p['W_O']['two'],x['W_O']['two']; PT,XT=p['W_T']['two'],x['W_T']['two']
    n=lambda M: np.abs(M).max()
    print(name,'closed',run(P,PT),'| exact occ rows',run(Xx,PT),'| exact target rows',run(P,XT),'| both',run(Xx,XT),'| AO image occ',run(img_O,PT),'| AO image both',run(img_O,img_T),'| exact-integral kinetic',run(kin_O,PT),'| kinetic target rows (AO)',run(P,kin_T),'| kinetic target rows (site)',run(P,kin_Ts),
          '| max err: closed occ %.4f tgt %.4f; AOimg occ %.4f tgt %.4f; kin %.4f; kin tgt AO %.4f site %.4f (scale %.3f)'%(n(P-Xx),n(PT-XT),n(img_O-Xx),n(img_T-XT),n(kin_O-Xx),n(kin_T-XT),n(kin_Ts-XT),n(Xx)),flush=True)
