"""Many detected wall planes that cross, repeat or stand alone -> plain houses: straight fronts, and side walls only where a front ends.
Run after chunk.py for the whole loop at once: cache/chunk/*/planes.pkl -> walls.pkl, which every later step reads through walls(k)."""
import numpy as np,pickle,os,sys,json
def walls(k):
    """[(c,d,n,u0,gz,g,mask)], n pointing to the street"""
    return pickle.load(open(f'cache/chunk/{k}/walls.pkl','rb'))
def pieces(v,f):
    """vertices of every connected piece: one per wall, corners merely touch"""
    from scipy.sparse import coo_matrix;from scipy.sparse.csgraph import connected_components
    n=len(v);_,l=connected_components(coo_matrix((np.ones(2*len(f)),(np.r_[f[:,0],f[:,1]],np.r_[f[:,1],f[:,2]])),(n,n)),directed=False);return [np.flatnonzero(l==i) for i in range(l.max()+1)]
def corners(v,P,A,B,h):
    """A low, A high, B low, B high of the piece that is the wall A-B, or None"""
    best=(.6,None)
    for J in P:
        w=v[J];D=[np.hypot(*(w[:,:2]-X).T)+1e3*((w[:,2]>h/2)!=up) for X in(A,B) for up in(0,1)];e=max(x.min() for x in D)
        if e<best[0]:best=(e,[int(J[x.argmin()]) for x in D])
    return best[1]
def shown(k):
    """those relief.py has a photo for"""
    f=f'cache/chunk/{k}/relief.npz'
    if not os.path.exists(f):return []
    z=np.load(f);v=z['v'];P=pieces(v,z['f']);return [w for w in walls(k) if corners(v,P,w[0]+w[1]*w[3],w[0]+w[1]*(w[3]+len(w[6])*w[5]),w[6].shape[1]*w[5])]
def rects(pl):
    """planes [(..., k)] -> upright rectangles from the ground to the roof"""
    from solids import runs
    out=[]
    for c,d,n,u0,gz,g,mk,k in pl:
        top=np.where(mk.any(1),mk.shape[1]-mk[:,::-1].argmax(1),0)*g
        for a,b,h in runs(top,g):
            z=max(1,int(h/g));q=mk[a:b,:z]
            if h<2.4 or (b-a)*g<2 or q.mean()<.5:continue                                       # scraps and pieces in the air
            out.append(dict(A=c+d*(u0+a*g),B=c+d*(u0+b*g),d=d,n=n,h=h,gz=gz,g=g,L=(b-a)*g,k=k))
    return out
def cut(f,u,v):
    f=dict(f,A=f['A']+f['d']*u,B=f['A']+f['d']*v,L=v-u);return f
def tidy(pl,street):
    """street(points) -> nearest point of the street"""
    R=rects(pl)
    for f in R:M=(f['A']+f['B'])/2;q=street(M[None])[0]-M;f['dist']=np.hypot(*q);f['face']=float(f['n']@q)/max(f['dist'],.1)
    end=lambda f:min(np.hypot(*(street(f[e][None])[0]-f[e])) for e in'AB')
    F=sorted((f for f in R if f['face']>.5 and f['L']>=3 and end(f)>(8.5 if f['face']<.9 else 7.5)),key=lambda f:-f['L']*min(f['h'],25));K=[]
    while F:                                                                                     # largest first; the others only fill what it leaves open
        f=F.pop(0);free=[(0.,f['L'])]
        for a in K:
            if abs(f['A'][0]-a['A'][0])+abs(f['A'][1]-a['A'][1])>160:continue
            if f['n']@a['n']<-.5:continue
            if abs(f['d']@a['d'])<.96:                                                           # at an angle: a chamfered corner may touch a front, nothing crosses it or hides behind it
                p=[((f['A']+f['d']*x-a['A'])@a['d'],(f['A']+f['d']*x-a['A'])@a['n']) for x in np.linspace(0,f['L'],9)];inn=[y for x,y in p if 1<x<a['L']-1];crs=[y for x,y in p if -2<x<a['L']+2]
                if (crs and min(crs)<-1 and max(crs)>1) or (inn and (sum(-14<y<3 for y in inn)>4 and not(f['h']>a['h']+3 and max(inn)<-1))):free=[]
                continue
            u=sorted(((a['A']-f['A'])@f['d'],(a['B']-f['A'])@f['d']));lo,hi=max(0,u[0]-.3),min(f['L'],u[1]+.3)
            if hi-lo<.5:continue
            back=-((f['A']+f['d']*(lo+hi)/2)-a['A'])@a['n'];up=f['h']-a['h']                      # metres f stands behind a
            if back<-12 or back>60:continue                                    # the other side of the street
            if (back>1 and up>3 and hi-lo>5) or (back<-3 and up<-2 and f['L']>4):continue         # a tower behind it, or something low before it
            free=[(p,q) for x,y in free for p,q in((x,min(y,lo)),(max(x,hi),y)) if q-p>=3]
        if free==[(0.,f['L'])]:K.append(f)
        elif free:F=sorted(F+[cut(f,*x) for x in free],key=lambda f:-f['L']*min(f['h'],25))
    for f in K:                                                                                  # a narrow strip a little before or behind its big neighbour: flush with it
        if f['L']>9:continue
        for a in sorted(K,key=lambda a:-a['L']):
            if a['L']<=f['L'] or f['d']@a['d']<.96:continue
            w=(f['A']-a['A'])@a['n'],(f['B']-a['A'])@a['n'];u=sorted(((f['A']-a['A'])@a['d'],(f['B']-a['A'])@a['d']))
            if .15<max(map(abs,w))<3 and (-3<u[0]-a['L']<3 or -3<u[1]<3):f['A']=f['A']-a['n']*w[0];f['B']=f['B']-a['n']*w[1];x=f['B']-f['A'];f['L']=np.hypot(*x);f['d'],f['n']=x/f['L'],a['n'].copy();break
    for _ in range(2):
        for i,f in enumerate(K):                                                                 # neighbours in one line: close the gap, same roof if nearly so
            for a in K[:i]:
                if f['d']@a['d']<.96:continue
                for e,o in(('B','A'),('A','B')):
                    w=a[e]-f[o]
                    if abs(w@a['n'])<1.2 and np.hypot(*w)<3:f[o]=a[e].copy();x=f['B']-f['A'];f['L']=np.hypot(*x);f['d']=x/f['L'];f['n']=np.array([-f['d'][1],f['d'][0]])*(1 if np.array([-f['d'][1],f['d'][0]])@f['n']>0 else -1)
                    else:continue
                    if abs(f['h']-a['h'])<1.5:f['h']=a['h']
    for i,f in enumerate(K):                                                                     # fronts at an angle meet in one corner
        for a in K[:i]:
            if abs(f['d']@a['d'])>.985 or f['n']@a['n']<-.3 or abs(f['h']-a['h'])>12:continue
            for e in'AB':
                for o in'AB':
                    if .01<np.hypot(*(a[e]-f[o]))<3.5:
                        x=np.linalg.solve(np.array([f['d'],-a['d']]).T,a['A']-f['A']);X=f['A']+f['d']*x[0];ok=max(np.hypot(*(X-a[e])),np.hypot(*(X-f[o])))<4
                        for w,j in((a,e),(f,o)) if ok else ():
                            y=w['B']if j=='A'else w['A']
                            if np.hypot(*(X-y))>2.5:w[j]=X.copy();w['L']=np.hypot(*(w['B']-w['A']))
    for f in list(K):                                                                            # blades: narrow and far above everything beside them
        if f['h']>4*f['L'] or (f['L']<6 and f['h']>9):
            nb=[a['h'] for a in K if a is not f and abs(a['d']@f['d'])>.8 and min(np.hypot(*(a[x]-f[y])) for x in'AB' for y in'AB')<3]
            if nb:f['h']=min(f['h'],max(nb))
            elif f['L']<5:K=[x for x in K if x is not f]
    K=[f for f in K if f['L']*f['h']>(40 if f['h']>4 else 90) or any(a is not f and min(np.hypot(*(a[x]-f[y])) for x in'AB' for y in'AB')<3 for a in K)]      # a scrap standing alone in the open
    S=[]
    for f in K:
        for e in'AB':
            best=None;out=f['d']*(1 if e=='B' else -1)
            if any(a is not f and abs(a['d']@f['d'])>.8 and min((a[y]-f[e])@out for y in'AB')<1.5 and max((a[y]-f[e])@out for y in'AB')>1.5 and -3<min((a[y]-f[e])@f['n'] for y in'AB') and max((a[y]-f[e])@f['n'] for y in'AB')<4 and a['h']>f['h']-3 for a in K):continue    # the row goes on: no side to see
            for w in R:
                if w['face']>.75 or abs(w['d']@f['d'])>.75 or w['L']<3:continue
                p,q=(w['A'],w['B']) if (w['A']-f[e])@f['n']>(w['B']-f[e])@f['n'] else (w['B'],w['A'])    # p nearer the street
                t=w['d'];x=f['A']+f['d']*(((p-f['A'])@w['n'])/(f['d']@w['n']));gap=np.hypot(*(x-f[e]));back=-(q-f[e])@f['n']      # where its line meets the front
                if gap>2.5 or back<3 or -(p-f[e])@f['n']>5 or w['h']<.5*min(f['h'],12):continue
                if best is None or w['L']*w['h']>best[0]:best=(w['L']*w['h'],q-(x-f[e]),w)
            if best:
                q,w=best[1:];x=q-f[e];l=min(np.hypot(*x),12.);d=x/np.hypot(*x);n=np.array([-d[1],d[0]]);n=n if n@w['n']>0 else -n
                if n@out<0:continue                                                               # looks into the house
                S.append(dict(w,A=f[e],B=f[e]+d*l,d=d,n=n,L=l,h=f['h'] if w['h']>f['h']-2.5 else w['h'],side=1))
    return [(f['A'],f['d'],f['n'],0.,f['gz'],f['g'],np.ones((max(1,round(f['L']/f['g'])),max(1,round(f['h']/f['g']))),bool),f['k']) for f in K+S]
if __name__=='__main__':
    X,Y=np.array([1.,0]),np.array([0,1.]);P=lambda c,d,n,L,h:(np.array(c,float),d,n,0.,0.,.25,np.ones((int(L*4),int(h*4)),bool),0);st=lambda p:np.c_[p[:,0],0*p[:,1]]
    o=tidy([P((0,10),X,-Y,20,12),P((2,11),X,-Y,15,10),P((20.5,10.5),Y,X,14,12),P((40,12),Y,X,9,9),P((5,16),X,-Y,10,30)],st)       # a double, a side wall, a stray wall, a tower behind
    assert len(o)==3 and [round(len(x[6])/4) for x in o]==[10,20,12] or print([(x[0],len(x[6])/4) for x in o]);assert np.allclose(o[2][0],[20,10])
    if 'test' not in sys.argv:
        from plan import frame;from scipy.spatial import cKDTree
        r,_=frame();T=cKDTree(r);K_=[int(x) for x in os.listdir('cache/chunk') if x.isdigit() and os.path.exists(f'cache/chunk/{x}/things.json')]
        al=[(q['c'],q['d'],q['n'],q['u0'],q['gz'],q['g'],np.unpackbits(q['mask'])[:np.prod(q['shape'])].reshape(q['shape']).astype(bool),k) for k in sorted(K_) for q in pickle.load(open(f'cache/chunk/{k}/planes.pkl','rb'))]
        X=json.load(open('tools/nowall.json'));al=[q for q in al if not any(np.hypot(*(q[0]+q[1]*(q[3]+len(q[6])*q[5]/2)-x[:2]))<x[2] for x in X)]      # [x, y, radius]: measured in the wrong place, checked by eye
        o=tidy(al,lambda p:r[T.query(p)[1]]);print('walls',len(al),'->',len(o))
        for k in K_:
            for f in('walls','walls0'):pickle.dump([x[:7] for x in o if x[7]==k],open(f'cache/chunk/{k}/{f}.pkl','wb'))      # walls0: gaps.py starts from it each time
