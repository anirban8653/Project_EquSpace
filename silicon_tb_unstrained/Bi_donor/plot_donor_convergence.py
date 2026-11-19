import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
Ns=[6,8,10,12,14,16]; A=5.43094
rows=[]
for N in Ns:
    d=np.load(f'bi_donor_{N}x{N}x{N}.npz', allow_pickle=False)
    E=d['energy_eV']; o=np.argsort(E); E=E[o]
    cbm=float(d['cbm_eV']); ec=float(d['Ec_box_eV']); don=int(d['donor_index'])
    ow=d['outer_weight'][o]; c=d['contact_proxy'][o]; rms=d['rms_radius_A'][o]
    # first 12 states: A1(2) T2-G7(2) T2-G8(4) E(4)
    sl={'A1':slice(0,2),'T2a':slice(2,4),'T2b':slice(4,8),'E':slice(8,12)}
    r=dict(N=N, L=N*A/10, off=1000*(ec-cbm))
    for k,s in sl.items():
        r[k+'_cbm']=1000*(cbm-E[s].mean()); r[k+'_box']=1000*(ec-E[s].mean())
        r[k+'_ow']=ow[s].mean(); r[k+'_rms']=rms[s].mean()
    r['A1_contact']=c[0:2].sum()
    rows.append(r)
g=lambda k: np.array([r[k] for r in rows])
N=np.array(Ns)
INK='#0b0b0b'; INK2='#52514e'; GRID='#e4e3df'; SURF='#fcfcfb'
C={'A1':'#2a78d6','T2a':'#eb6834','T2b':'#1baf7a','E':'#eda100'}
M={'A1':'o','T2a':'s','T2b':'^','E':'D'}
LAB={'A1':'1s(A$_1$)','T2a':'1s(T$_2$:Γ$_7$)','T2b':'1s(T$_2$:Γ$_8$)','E':'1s(E)'}
plt.rcParams.update({'font.size':10,'axes.edgecolor':INK2,'axes.labelcolor':INK,'xtick.color':INK2,'ytick.color':INK2,
                     'axes.facecolor':SURF,'figure.facecolor':SURF,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(2,2,figsize=(11,8))
def style(a,yl,title):
    a.set_xticks(Ns); a.set_xlabel('N (conventional cells per axis)'); a.set_ylabel(yl)
    a.grid(axis='y',color=GRID,lw=0.8); a.set_title(title,loc='left',color=INK,fontsize=11)
    sec=a.secondary_xaxis('top',functions=(lambda x:x*A/10, lambda l:l*10/A)); sec.set_xlabel('box length L (nm)',color=INK2); sec.tick_params(colors=INK2)
# (a) binding energies vs bulk CBM, A1 also vs Ec_box
a=ax[0,0]
a.axhspan(30,33,color='#ecebe7',zorder=0); a.text(16.3,31.5,'Mansir T$_2$/E\n~30–33 meV',fontsize=8,color=INK2,va='center')
a.axhline(71,color=INK2,ls=':',lw=1); a.text(16.3,71,'Mansir A$_1$\n~71 meV',fontsize=8,color=INK2,va='center')
for k in C:
    a.plot(N,g(k+'_cbm'),color=C[k],marker=M[k],ms=7,lw=2,mec='white',mew=1.5,zorder=3)
    a.text(N[0]-0.25,g(k+'_cbm')[0]+(4 if k=='A1' else {'T2a':5,'T2b':0,'E':-5}[k]),LAB[k],ha='right',va='center',fontsize=8.5,color=INK)
a.plot(N,g('A1_box'),color=C['A1'],ls='--',lw=1.2,marker='o',ms=6,mfc='white',mec=C['A1'],zorder=2)
a.text(10.2,g('A1_box')[2]+6,'A$_1$ measured from E$_c^{box}$',fontsize=8,color=INK2)
a.set_xlim(3.6,18.2); style(a,'binding energy below bulk CBM (meV)','(a) Donor levels vs box size')
# (b) splittings (reference-independent)
b=ax[0,1]
for k in ['T2a','T2b','E']:
    b.plot(N,g(k+'_cbm')*0+g('A1_cbm')-g(k+'_cbm'),color=C[k],marker=M[k],ms=7,lw=2,mec='white',mew=1.5)
    b.text(N[-1]+0.25,(g('A1_cbm')-g(k+'_cbm'))[-1],'A$_1$ − '+LAB[k].replace('1s',''),fontsize=8.5,va='center',color=INK)
b.axhline(71-32,color=INK2,ls=':',lw=1); b.text(6,71-32-0.35,'Mansir (converged): ~38–41 meV',fontsize=8,color=INK2,va='top')
b.set_ylim(26.5,40.5)
b.set_xlim(5.4,19.5); style(b,'valley-orbit splitting (meV)','(b) Splittings from 1s(A$_1$)')
# (c) outer weight
c=ax[1,0]
for k in ['A1','T2b']:
    c.plot(N,g(k+'_ow'),color=C[k],marker=M[k],ms=7,lw=2,mec='white',mew=1.5)
    c.text(N[-1]+0.25,g(k+'_ow')[-1],LAB[k],fontsize=8.5,va='center',color=INK)
c.axhline(0.49,color=INK2,ls=':',lw=1); c.text(6,0.50,'uniform state ≈ 0.49',fontsize=8,color=INK2,va='bottom')
c.set_ylim(0,0.56); c.set_xlim(5.4,18.5); style(c,'weight in outer 20% of box','(c) Containment in the box')
# (d) contact density
d=ax[1,1]
d.plot(N,g('A1_contact'),color=C['A1'],marker=M['A1'],ms=7,lw=2,mec='white',mew=1.5)
for x,y in zip(N,g('A1_contact')): d.text(x,y+0.0006,f'{y:.4f}',ha='center',fontsize=8,color=INK2)
d.set_xlim(5.4,16.6); d.set_ylim(0.029,0.0445); style(d,'|c$_s$ + 0.058 c$_{s*}$|$^2$ at Bi (Kramers pair)','(d) 1s(A$_1$) contact density')
fig.suptitle('Bi donor in a periodic Si box (sp$^3$d$^5$s* TB, minimum-image potential): convergence with box size',x=0.01,ha='left',color=INK,fontsize=12)
fig.tight_layout(); fig.savefig('/mnt/user-data/outputs/bi_donor_convergence.png',dpi=160)
print(' N   L(nm)  Ecbox-CBM  A1(CBM)  A1(box)  T2G7  T2G8   E    A1-T2G7  A1-E  outerA1  contactA1  rmsA1(A)')
for r in rows:
    print(f"{r['N']:2d} {r['L']:6.2f} {r['off']:8.3f} {r['A1_cbm']:8.2f} {r['A1_box']:8.2f} {r['T2a_cbm']:6.2f} {r['T2b_cbm']:6.2f} {r['E_cbm']:6.2f} {r['A1_cbm']-r['T2a_cbm']:7.2f} {r['A1_cbm']-r['E_cbm']:6.2f} {r['A1_ow']:7.4f} {r['A1_contact']:9.4f} {r['A1_rms']:7.2f}")
