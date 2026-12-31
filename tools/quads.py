"""Single fronts put together by hand from the best photos, for places where cars only stand or turn and no depth can be measured.
tools/quads.json: _clear: points in houses that are gone; name -> at: a point in the house (null or nothing there: added), poly: its outline (counterclockwise, metres), h: height,
  fronts: [corner index, [left m, right m of the drawing], parts]; part = [photo id, 4 corners in the photo TL TR BR BL, [u0,v0,u1,v1] metres on the front];
  later parts cover earlier ones. Photo corners are read off `quads.py look <id> out.jpg [x0 y0 x1 y1]` (lens removed, 1400x900 units).
bake -> public/data/quads.json, public/tex/f/q_*.webp and the outline in buildings.json; run after world.py"""
from common import *
import cv2
F=.55;W,H=1400,900;PX=28                                                # pixels per metre on the front
DASH=[.5557,-.2323,.0325]                                              # the 2026 dashcam; Mapillary's own values for it jump
def photos(ids):
    ids=set(map(str,ids));return {str(i['id']):i for i in load_images() if str(i['id']) in ids}
def flat(i,s=3):
    """photo without lens distortion, s times the 1400x900 units"""
    p=f"cache/full/{i['id']}.jpg";os.makedirs('cache/full',exist_ok=True)
    if not os.path.exists(p):open(p,'wb').write(get(graph('',ids=str(i['id']),fields='thumb_original_url')[str(i['id'])]['thumb_original_url']))
    im=cv2.imread(p);h,w=im.shape[:2];m=max(h,w);k=DASH if w==1920 and i['captured_at']>1.77e12 else (list(i['camera_parameters'])+[0,0])[:3]
    x,y=np.meshgrid((np.arange(W*s)/s-W/2)/(F*W),(np.arange(H*s)/s-H/2)/(F*W));q=x*x+y*y;d=1+k[1]*q+k[2]*q*q;u,v=k[0]*m*x*d+w/2,k[0]*m*y*d+h/2;ok=(1+3*k[1]*q+5*k[2]*q*q>.05)&(u>3)&(v>3)&(u<w-4)&(v<h-4)
    return cv2.remap(im,u.astype('f4'),v.astype('f4'),cv2.INTER_CUBIC),cv2.erode(ok.astype('u1'),np.ones((9,9)))
def look(i,out,b):
    im=flat(i,2)[0][2*b[1]:2*b[3],2*b[0]:2*b[2]];s=1900/im.shape[1];im=cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC);s*=2
    for a in(0,1):
        for x in range(b[a]//50*50+50,b[a+2],50):
            p=int((x-b[a])*s);c=(0,255,255) if x%100 else (0,0,255);cv2.line(im,(0,p) if a else (p,0),(im.shape[1],p) if a else (p,im.shape[0]),c,1);cv2.putText(im,str(x),(2,p-2) if a else (p+2,12),0,.5,(0,0,255),1)
    cv2.imwrite(out,im)
def front(uu,h,parts,P,cache):
    n,m=round((uu[1]-uu[0])*PX),round(h*PX);T=np.zeros((m,n,3),'f4');A=np.zeros((m,n),'f4')
    for id_,quad,(u0,v0,u1,v1) in parts:
        if id_ not in cache:cache[id_]=flat(P[id_])
        im,ok=cache[id_];d=np.float32([[(u-uu[0])*PX,(h-v)*PX] for u,v in((u0,v1),(u1,v1),(u1,v0),(u0,v0))]);M=cv2.getPerspectiveTransform(np.float32(quad)*3,d)
        x=cv2.warpPerspective(im,M,(n,m),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REPLICATE).astype('f4');g=cv2.warpPerspective(ok,M,(n,m),flags=cv2.INTER_NEAREST)
        k=np.zeros((m,n),'u1');cv2.fillConvexPoly(k,np.round(d).astype(int),1);g=np.minimum(g,k)
        b=A>.5;c=b&(g>0)
        if c.sum()>2000:x*=np.clip((np.median(T[c],0)+8)/(np.median(x[c],0)+8),.75,1.35)            # same light as what is there already
        w=cv2.GaussianBlur(g.astype('f4'),(0,0),5)*g;w=np.where(b,np.clip(w*2-1,0,1),g)[...,None];T=T*(1-w)+x*w;A=np.maximum(A,g)
    miss=1-A.mean();T=cv2.inpaint(np.clip(T,0,255).astype('u1'),(A<.5).astype('u1'),5,cv2.INPAINT_TELEA) if miss>0 else np.clip(T,0,255).astype('u1');return T,miss
def bake():
    from shapely.geometry import Polygon,Point
    S=json.load(open('tools/quads.json'));clear=S.pop('_clear');P=photos({p[0] for s in S.values() for f in s['fronts'] for p in f[2]});out=[];bp='public/data/buildings.json';B=json.load(open(bp));O=[Polygon(np.reshape(b[1:],(-1,2))/10) for b in B];cache={}
    for x in clear:
        for i,o in enumerate(O):
            if o.contains(Point(x)):c=[round(v*10) for v in x];B[i]=[0,*c,c[0]+1,c[1],c[0],c[1]+1]              # flat on the ground: the numbers of the other houses stay
    for name,s in S.items():
        q=np.array(s['poly'],float);assert Polygon(q).exterior.is_ccw,name;new=[s['h'],*(int(round(v*10)) for v in q.ravel())];j=[i for i,b in enumerate(B) if b==new] or ([i for i,o in enumerate(O) if o.contains(Point(s['at']))] if s['at'] else []) or [len(B)]
        B+=[0]*(j[0]==len(B));B[j[0]]=new
        for c,uu,parts in s['fronts']:
            n=f'q_{name}_{c}';z=f'cache/{n}.json';me=json.dumps([uu,s['h'],parts])
            if os.path.exists(z) and open(z).read()==me:T=cv2.imread(f'cache/{n}.jpg')                    # nothing new here
            else:
                T,miss=front(uu,s['h'],parts,P,cache);w=min(2048,T.shape[1]);T=cv2.resize(T,(w,round(T.shape[0]*w/T.shape[1])),interpolation=cv2.INTER_AREA);cv2.imwrite(f'public/tex/f/{n}.webp',T,[cv2.IMWRITE_WEBP_QUALITY,82]);cv2.imwrite(f'cache/{n}.jpg',T);open(z,'w').write(me);print(n,T.shape,'without photo %.0f%%'%(miss*100))
            a,b=q[c],q[(c+1)%len(q)];out.append([n,*a.round(2).tolist(),*b.round(2).tolist(),s['h'],(T.reshape(-1,3).mean(0)[::-1]/255).round(3).tolist()])
    json.dump(B,open(bp,'w'),separators=(',',':'));json.dump(out,open('public/data/quads.json','w'),separators=(',',':'))
if __name__=='__main__':
    if sys.argv[1:2]==['look']:look(photos([sys.argv[2]])[sys.argv[2]],sys.argv[3],list(map(int,sys.argv[4:8])) or [0,0,W,H])
    else:bake()
