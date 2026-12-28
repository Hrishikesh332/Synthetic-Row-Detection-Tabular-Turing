"""share of the plain-value network per table, with the exact formula of addraw.py: (1-s)*main + s*plain, pair 1-4 with the special trees; label-free score of out/usc.py (own scale), .5*all + pres; choice with a penalty around the present shares, checked on unseen halves and on the labelled rows
python out/shr.py COMPO DETRUN MAINRUN PLAIN OUT    env LAMS, PAIRW (network:trees of the pair:plain for 1-4)"""
import sys, os; sys.path.insert(0,'.'); sys.path.insert(0,'out'); a=sys.argv[1:]; sys.argv=['x']; from cms import *; from joblib import Parallel, delayed
CO,DR,MN,PL,OUT=a[:5]; K=pd.read_pickle(f'out/compo3_{CO}.pkl'); SH=np.arange(0,1.01,.1); SC=np.exp(np.arange(-.9,.91,.1)); T=['T%02d'%i for i in range(1,39)]; FEW=('T06','T23','T36','T03','T13','T17','T38','T16')
S0=lambda t: dict(T17=.13,T38=.52,T22=.37,T29=.37,T30=.37,T33=.37,T37=.37,T27=.37).get(t,.22 if t in FEW else .57)
if os.environ.get('N3T'):                                                                    # present shares from the settings file (N3T, N3, N3S)
    _N={t:[float(v) for v in x.split('=')[1].split(':')] for x in os.environ['N3T'].split(',') if x for t in x.split('=')[0].split('+')}; _d=[[float(v) for v in os.environ.get(k,d).split(':')] for k,d in (('N3','.45:0:.6'),('N3S','.78:0:.22'))]; S0=lambda t: round((lambda c: c[2]/(c[0]+c[1]+c[2]))(_N.get(t,_d[1] if t in FEW else _d[0])),2)
P1=[float(x) for x in os.environ.get('PAIRW','.1:.5:.6').split(':')]; P2=[float(x) for x in os.environ.get('PAIRS','.4:.3:.4').split(':')]
def wauc(p,n,w): o=np.argsort(n,kind='mergesort'); n,w=n[o],np.r_[0,np.cumsum(w[o])]; return ((w[np.searchsorted(n,p,'left')]+w[np.searchsorted(n,p,'right')])/2).mean()/w[-1]
def zpair(t,ids):
    o=[]
    for d in os.environ.get('G14Z','out/g14+out/g14x').split('+'):
        g=f'{d}/{t}.pkl'
        if os.path.exists(g): r=pd.read_pickle(g); s=pd.Series(np.asarray(r['z'],float),index=np.asarray(r['rid']).astype(str)); o.append(s[~s.index.duplicated()].reindex(ids).values)
    return np.mean(o,0) if o else None
def mix(M,V,z,s,t,tot=1.03):
    B=nm(tot*((1-s)*M+s*V)); c=P2 if t in FEW else P1
    if z is not None: p=c[0]*(M[:,0]-M[:,3])+c[1]*np.nan_to_num(z)+c[2]*(V[:,0]-V[:,3]); m=np.logaddexp(B[:,0],B[:,3]); B=B.copy(); B[:,0]=m-np.logaddexp(0,-p); B[:,3]=m-np.logaddexp(0,p)
    return B
def one(t):
    b=base(CO,DR,[t])[t]; nT=b['nT']; M,V=model(MN,t,b['ids']),model(PL,t,b['ids']); z=zpair(t,b['ids']); w=b['w']; k=w>.01; n=np.asarray(K[t]['n'],float); q=b['q']; lc=np.log(9*n/n.sum()+1e-9); lp=np.where(q,np.log(q.sum()*np.where(q,n,0)/max(n[q].sum(),1)+1e-9),-60.); S=np.zeros((len(SH),len(SC),k.sum()),np.float32); A={}; ref=mix(M,V,z,S0(t),t); Q=nm(ref[:nT]+np.log(n+1e-6))
    for i,s in enumerate(SH):
        B=mix(M,V,z,s,t); m=B[:nT][k]
        for j,c in enumerate(SC): L=nm(c*m); S[i,j]=w[k]*(.5*np.logaddexp.reduce(L+lc,1)+np.logaddexp.reduce(L+lp,1)-np.logaddexp.reduce(L+np.where(q,0,-60.),1))
        for g in sorted(set(b['lab'])): h=int(g[1])-1; y=n.copy(); y[h]=0; x=B+np.log(np.maximum(y/y.sum(),1e-3))[None]; x[:,h]=B[:,h]; v=B[:,h]-np.logaddexp.reduce(np.delete(x,h,1),1); A.setdefault(g,[]).append(wauc(v[np.where(b['lab']==g)[0]+nT],v[:nT],w*(1-np.exp(Q[:,h]))))
    return t,S,A
R={r[0]:r[1:] for r in Parallel(6)(delayed(one)(t) for t in T)}; pc=np.log(SC)**2/2/.25**2
def val(S): return (S-pc[None]).max(1)              # best own scale per share
D={t:int(np.argmin(abs(SH-S0(t)))) for t in T}; rs=np.random.RandomState(0); LA=[float(x) for x in os.environ.get('LAMS','0,15,40,100,250').split(',')]; pen={t:(SH-S0(t))**2 for t in T}
print('labelled with the present shares %.5f | only generators 1 and 4 %.5f'%(np.mean([v[D[t]] for t in T for v in R[t][1].values()]),np.mean([v[D[t]] for t in T for g,v in R[t][1].items() if g in ('G1','G4')])),end=' | ')
print('sum with the present shares %.1f, best %.1f'%(sum(val(R[t][0].sum(2))[D[t]] for t in T),sum(val(R[t][0].sum(2)).max() for t in T)))
for l in ([] if os.environ.get('QUICK') else LA):
    g=[]
    for r in range(10):
        x=0
        for t in T:
            S=R[t][0]; h=rs.rand(S.shape[2])<.5
            for u,v in ((h,~h),(~h,h)): i=int(np.argmax(val(2*S[:,:,u].sum(2))-l*pen[t])); e=val(S[:,:,v].sum(2)); x+=e[i]-e[D[t]]
        g.append(x)
    ch={t:int(np.argmax(val(R[t][0].sum(2))-l*pen[t])) for t in T}; d=np.array([v[ch[t]]-v[D[t]] for t in T for v in R[t][1].values()]); print(f'penalty {l:g}: unseen half {np.mean(g):+.1f} ± {np.std(g):.1f} | all rows {sum((lambda e: e[ch[t]]-e[D[t]])(val(R[t][0].sum(2))) for t in T):+.1f} | labelled {np.mean([v[ch[t]] for t in T for v in R[t][1].values()]):.4f} {d.mean():+.5f} ± {d.std()/len(d)**.5:.5f}')
    print('   '+' '.join(f'{t}:{SH[D[t]]:.1f}>{SH[ch[t]]:.1f}({(lambda e: e[ch[t]]-e[D[t]])(val(R[t][0].sum(2))):+.0f})' for t in T if ch[t]!=D[t]))
pd.to_pickle({t:(val(R[t][0].sum(2)),R[t][1]) for t in T},OUT)
