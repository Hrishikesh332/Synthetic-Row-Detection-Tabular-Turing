"""plain-value networks of one table: label-free score (out/usc.py, all and pres) of the finished mixture for several mixtures of the networks, with halves of the rows.   python out/nnsel.py COMPO DETRUN MAINRUN TABLES NAME=SPEC ..      SPEC folder:w+folder:w     MAINRUN = build with PLAIN= GRPF= TILTF= (main models), shares from env N3T, N3, N3S, pair weights PAIRW, PAIRS, pair models G14Z
prints for every table the score of the plain networks alone inside the finished mixture against the first, with the standard error over rows"""
import sys, os; sys.path.insert(0,'.'); sys.path.insert(0,'out'); A=sys.argv[1:]; CO,DR,MN=A[:3]; TB=A[3].split(','); SP=[x.split('=',1) for x in A[4:]]
sys.argv=['x','--'];
src=open('out/shr.py').read(); src=src[:src.index('R={r[0]:r[1:]')].replace('CO,DR,MN,PL,OUT=a[:5]','PL=OUT=""').replace("a=sys.argv[1:]","a=[]"); exec(src.split('"""',2)[2],globals())
def sc(t,M,V,z,b,s):
    nT=b['nT']; w=b['w']; k=w>.01; n=np.asarray(K[t]['n'],float); q=b['q']; lc=np.log(9*n/n.sum()+1e-9); lp=np.where(q,np.log(q.sum()*np.where(q,n,0)/max(n[q].sum(),1)+1e-9),-60.); B=mix(M,V,z,s,t); m=B[:nT][k]; best=None
    for c in SC:
        L=nm(c*m); x=w[k]*np.logaddexp.reduce(L+lc,1); y=w[k]*(np.logaddexp.reduce(L+lp,1)-np.logaddexp.reduce(L+np.where(q,0,-60.),1)); v=(.5*x+y).sum()-np.log(c)**2/2/.25**2
        if best is None or v>best[0]: best=(v,x,y)
    return best[1],best[2],B
for t in TB:
    b=base(CO,DR,[t])[t]; M=model(MN,t,b['ids']); z=zpair(t,b['ids']); s=S0(t); o=[]
    for nm_,sp in SP:
        P=[(x.rsplit(':',1)[0],float(x.rsplit(':',1)[1])) if ':' in x else (x,1.) for x in sp.split('+')]; Q=[(model(f,t,b['ids']),w) for f,w in P if os.path.exists(f'out/{f}/{t}.pkl')]
        if not Q: continue
        V=nm(sum(v*w for v,w in Q)/sum(w for _,w in Q)); x,y,B=sc(t,M,V,z,b,s); o.append((nm_,x,y,B))
    if not o: continue
    r0=o[0]; T_=[]
    for nm_,x,y,B in o:
        d,e=x-r0[1],y-r0[2]; T_.append(f"{nm_} {d.sum():+.1f}±{d.std()*len(d)**.5:.1f} | {e.sum():+.1f}±{e.std()*len(e)**.5:.1f}")
    print(t,'share %.2f'%s,'  '.join(T_),flush=True)
