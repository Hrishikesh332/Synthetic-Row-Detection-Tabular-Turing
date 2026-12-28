"""Do related tables put the same original columns on the same side of the G2 split?   column maps from out/fam2, fam4, sibmap2"""
import common_i, pandas as pd, numpy as np, glob, os
S={'T03':'.xx..x...x','T06':'....x.xx.x','T13':'.xxx.....x','T23':'.xxx.....x','T36':'..x..x.xx.','T26':'..x.xx..x.x.','T38':'.xx...xx..x.','T34':'x..xxx......xx.','T01':'x...x.xx..x.....x..x.xx','T19':'..xxx.x...x.x...','T20':'...xx...xx...xxx.','T21':'.xxx...x.x.x..','T24':'.xxx...x.x.x....x.','T33':'.xxx...x.x.x....x.','T28':'..x.x.xx..x.x..','T29':'....x.x..xxxx..','T30':'.x..x.x....x..xxx','T25':'.x....xx..x','T04':'...x.x..x.x...xxx.x..x.x.','T05':'.....x....xx..xxxx.xx.','T07':'...xxx.x..x..xx....x','T10':'.....x.xxxx.x.x....x.x','T11':'...x.xx.x.x..x.x....xx','T12':'....x..x...x..x.x.x.x.xxx...xx','T18':'x....x.xxxx...x..x.x..xx...','T32':'.xx...xx...x.xx..x...x','T35':'.....x...xxxx...xx..x.xx..','T09':'x..xxx.xx.x.....x.x...x...'}
for d in ('fam2','fam4','sibmap2'):
    for f in sorted(glob.glob(f'out/{d}/*.pkl')):
        M=pd.read_pickle(f)
        if d=='fam2' and f.endswith(sorted(glob.glob('out/fam2/*.pkl'))[0][-11:]): print(f,type(M),str(M)[:700])
        elif f==sorted(glob.glob(f'out/{d}/*.pkl'))[0]: print(f,type(M),str(M)[:500])
print('-----'); D=os.environ.get('DATA','../train'); cols={}
for t in S:
    c=[x for x in pd.read_csv(f'{D}/{t}.csv',nrows=3).columns if x not in ('row_id','label','id','table_id')]; cols[t]=c; assert len(c)==len(S[t]),(t,len(c),len(S[t]),c)
for d in ('fam2','fam4'):
    for f in sorted(glob.glob(f'out/{d}/*.pkl')):
        M=pd.read_pickle(f); t,u=os.path.basename(f)[:-4].split('_')
        pr=[(x[0],x[1],round(float(x[-1]),2)) for x in list(M['num'])+list(M['cat'])]
        if t in S and u in S:
            a=[S[t][cols[t].index(p)] for p,q,_ in pr]; b=[S[u][cols[u].index(q)] for p,q,_ in pr]; same=sum(x==y for x,y in zip(a,b)); print(d,t,u,'mapped',len(pr),'t',''.join(a),'u',''.join(b),'same side %d'%same,'both first %d'%sum(x==y=='x' for x,y in zip(a,b)))
        else: print(d,t,u,'mapped',len(pr),'(split of one table unknown)')
print({t:sum(ch=='x' for ch in s)/len(s) for t,s in list(S.items())[:4]})
