#!/usr/bin/env python3
"""CapTrade: fit real crown-cap photo centres and rim sizes.

Requires numpy, scipy, Pillow. Coordinates are in EXIF-corrected original photo
pixels. Output contains [x,y,radius] in the original order; no IDs are changed.
Use a rough grid (4 corner centres + row lengths) or rough individual seeds.
The preview uses the same mask geometry as CapTrade. Review every row before
publishing; the source may cut off or obscure parts of a cap.
"""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps,ImageDraw
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import cdist

angles=np.arange(100)*2*np.pi/100
co=np.cos(angles); si=np.sin(angles)
# Approximate grid locations via a robust quadratic model; exceptions are retained
# if the supplied location is close enough to the model.
def grid_prior(rough, refined, rc):
    r,c=rc.T
    z=np.stack([r*0+1,r,c,r*c,r*r,c*c],axis=1)
    w=np.ones(len(r))
    m=(refined+rough)/2
    for _ in range(5):
        fit=z@np.linalg.lstsq(z*w[:,None],m*w[:,None],rcond=None)[0]
        err=np.linalg.norm(m-fit,axis=1)
        w=np.minimum(1,12/np.maximum(err,1))
    # Grid prior fixes grossly misplaced points without overriding local irregularities.
    off=refined-fit; d=np.linalg.norm(off,axis=1)
    return fit+off*np.minimum(0.75,14/np.maximum(d,1))[:,None],fit

def grad(im):
    a=np.asarray(im).astype(np.float32)/255
    a=gaussian_filter(a,(1.05,1.05,0))
    gy,gx=np.gradient(a,axis=(0,1))
    return gx,gy

def fit_one(gx,gy,p,pitch):
    h,w=gx.shape[:2]
    off=np.arange(-20,21,2)
    xx,yy=np.meshgrid(off,off); centers=np.stack([xx.ravel(),yy.ravel()],axis=-1)+p
    radius=np.arange(max(35,int(pitch*.35)),min(66,int(pitch*.60))+1,1)
    # Ring gradients: use radial contrast in any RGB channel. Clipped edge
    # sectors are excluded rather than hallucinating unseen content.
    X=np.rint(centers[:,0,None,None]+radius[None,:,None]*co).astype(int)
    Y=np.rint(centers[:,1,None,None]+radius[None,:,None]*si).astype(int)
    ok=(X>=1)&(X<w-1)&(Y>=1)&(Y<h-1)
    X=np.clip(X,0,w-1); Y=np.clip(Y,0,h-1)
    radial=np.sqrt(np.sum((gx[Y,X]*co[None,None,:,None]+gy[Y,X]*si[None,None,:,None])**2,axis=-1))
    v=np.minimum(radial,0.22)*ok
    # Mean and sector coverage reward circular edges, not isolated letters.
    mean=v.sum(axis=-1)/np.maximum(ok.sum(axis=-1),1)
    coverage=((v>.038)&ok).sum(axis=-1)/np.maximum(ok.sum(axis=-1),1)
    score=mean*(.55+.45*coverage)
    # Strong inner face ridge and outer rim should agree on centre. Inner face
    # is less affected by cast shadows than the outer edge.
    inner=(radius>=pitch*.35)&(radius<=pitch*.47)
    outer=(radius>=pitch*.44)&(radius<=pitch*.57)
    inner_score=(score[:,inner]*(1-.25*((radius[inner]/pitch-.415)/.065)**2)).max(axis=1)
    outer_score=(score[:,outer]*(1-.18*((radius[outer]/pitch-.495)/.075)**2)).max(axis=1)
    f=inner_score*.58+outer_score*.42 - .000018*np.sum((centers-p)**2,axis=1)
    k=f.argmax()
    # Estimate the face radius and outer radius separately. The latter is never
    # smaller than the face + 6 px or the expected physical rim.
    rr=radius[inner][np.argmax(score[k,inner])]
    ro=radius[outer][np.argmax(score[k,outer]*(1-.25*((radius[outer]/pitch-.50)/.075)**2))]
    rout=max(rr+6,ro+2,pitch*.475)
    rout=min(rout,pitch*.57)
    return np.array([*centers[k],rout,rr,ro,float(f[k])])

def crop_geometry(im,x,y,r):
    """Match the app's edge-aware source-space crop (v0.47 and later)."""
    dist=np.array([x,im.width-x,y,im.height-y])
    edge=dist<r+9
    clearance=max(7,r*.13) if edge.any() else 3
    D=r+clearance+5 if edge.any() else r+9
    shift_x=(max(0,r+3-dist[0])-max(0,r+3-dist[1]))/2
    shift_y=(max(0,r+3-dist[2])-max(0,r+3-dist[3]))/2
    return edge,clearance,D,shift_x,shift_y

def preview(im,found,start,path):
    out=Image.new('RGB',(1000,((len(found)+9)//10)*110),'#ebedf0')
    d=ImageDraw.Draw(out)
    for i,(x,y,r) in enumerate(found):
        edge,clearance,D,shift_x,shift_y=crop_geometry(im,x,y,r)
        sq=im.transform((96,96),Image.Transform.EXTENT,
                        (x+shift_x-D,y+shift_y-D,x+shift_x+D,y+shift_y+D),
                        Image.Resampling.BICUBIC)
        coord=(np.arange(96)+.5-48)*D/48
        xx,yy=np.meshgrid(coord+shift_x,coord+shift_y)
        distance=np.hypot(xx,yy);safe=np.maximum(distance,1e-8)
        outwards=np.maximum.reduce([np.zeros_like(xx),-xx/safe if edge[0] else np.zeros_like(xx),
                    xx/safe if edge[1] else np.zeros_like(xx),
                    -yy/safe if edge[2] else np.zeros_like(xx),
                    yy/safe if edge[3] else np.zeros_like(xx)])
        R=r+3+(clearance-3)*np.sqrt(outwards)
        ma=np.where(distance<=R,255,0).astype(np.uint8)
        ma[(xx+x<0)|(xx+x>=im.width)|(yy+y<0)|(yy+y>=im.height)]=0
        for nx,ny,nr in found:
            dx,dy=nx-x,ny-y
            ds=np.hypot(dx,dy)
            if 1<ds<2*(r+16)+20:
                boundary=max((ds+r-nr)/2+1,min(r+3,ds-.8*nr))
                ma[(xx*dx+yy*dy)>boundary*ds]=0
        X=i%10*100+2;Y=i//10*110
        out.paste(sq,(X,Y),Image.fromarray(ma));d.text((X+28,Y+95),str(start+i),fill='black')
    out.save(path,quality=92)


def load_rows(seed_path,grid_path):
    if seed_path:
        rows=json.loads(Path(seed_path).read_text())
        if not rows or not all(isinstance(row,list) and row for row in rows):
            raise ValueError('Provide nonempty rows of [x,y] centres.')
        return rows
    spec=json.loads(Path(grid_path).read_text())
    TL,TR,BL,BR=np.array([spec[k] for k in ('top_left','top_right','bottom_left','bottom_right')],dtype=float)
    lengths=spec['row_lengths'];cols=max(lengths)
    if len(lengths)<2 or cols<2:raise ValueError('Use explicit seeds for a single row/column.')
    rows=[]
    for i,length in enumerate(lengths):
        v=i/(len(lengths)-1);left=TL*(1-v)+BL*v;right=TR*(1-v)+BR*v
        rows.append([(left+(right-left)*j/(cols-1)).tolist() for j in range(length)])
    return rows

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image')
    seed=parser.add_mutually_exclusive_group(required=True)
    seed.add_argument('--seeds',help='JSON nested rows of rough [x,y] centres')
    seed.add_argument('--grid',help='JSON with top_left, top_right, bottom_left, bottom_right and row_lengths')
    parser.add_argument('--refined',help='Optional previous [x,y] centres, same order')
    parser.add_argument('--diameter',type=float,help='Expected cap diameter in pixels; useful for irregular layouts')
    parser.add_argument('--no-grid',action='store_true',help='Do not use regular-grid model (CD cases / A4)')
    parser.add_argument('--overrides',help='JSON map of absolute cap number to manually checked [x,y,radius]')
    parser.add_argument('--start',type=int,default=1)
    parser.add_argument('--output',required=True)
    parser.add_argument('--review',required=True)
    opt=parser.parse_args()
    im=ImageOps.exif_transpose(Image.open(opt.image)).convert('RGB')
    rows=load_rows(opt.seeds,opt.grid)
    rough=np.array([p[:2] for row in rows for p in row],dtype=float)
    rc=np.array([(ri,ci) for ri,row in enumerate(rows) for ci,_ in enumerate(row)])
    refined=np.array(json.loads(Path(opt.refined).read_text()),dtype=float)[:,:2] if opt.refined else rough.copy()
    if refined.shape!=rough.shape:raise ValueError('The centre count must match the rows.')
    if len(rough)<2 and not opt.diameter:raise ValueError('Specify --diameter for a single cap.')
    if opt.no_grid or len(rough)<7:
        prior=refined
        distance=cdist(prior,prior);np.fill_diagonal(distance,np.inf)
        pitch=np.min(distance,axis=1) if len(rough)>1 else np.ones(1)
    else:
        prior,grid=grid_prior(rough,refined,rc)
        dist=cdist(grid,grid)
        adj=cdist(rc,rc,metric='cityblock')==1
        pitch=np.array([np.median(dist[i,adj[i]]) if adj[i].any() else np.inf for i in range(len(grid))])
    if opt.diameter:pitch[:]=opt.diameter/.98
    if not np.all(np.isfinite(pitch)) or np.any(pitch<=0):
        raise ValueError('Specify a valid spacing or expected cap diameter.')
    # Normalize high-resolution or small photos to the detector's calibrated
    # scale, then report coordinates in original pixels (not scaled pixels).
    median_pitch=float(np.median(pitch))
    scale=105/median_pitch if median_pitch<75 or median_pitch>135 else 1.0
    work=im if scale==1.0 else im.resize((round(im.width*scale),round(im.height*scale)),Image.Resampling.LANCZOS)
    prior_work,pitch_work=prior*scale,pitch*scale
    if np.any((pitch_work<65)|(pitch_work>150)):
        raise ValueError('Spacing varies too much. Use --diameter with measured approximate cap diameter.')
    gx,gy=grad(work)
    f=np.array([fit_one(gx,gy,p,sp) for p,sp in zip(prior_work,pitch_work)])
    f[:,1]+=np.interp(f[:,1],[0,work.height],[3.5,1.0])
    f[:,2]=np.minimum(np.maximum(f[:,2],pitch_work*.49)+2,pitch_work*.57+2)
    f[:,:3]/=scale
    if opt.overrides:
        for n,v in json.loads(Path(opt.overrides).read_text()).items():
            i=int(n)-opt.start
            if not 0<=i<len(f):raise ValueError('Override out of range: '+n)
            f[i,:3]=v
    result=np.round(f[:,:3],1)
    warnings=[]
    for i,(x,y,r) in enumerate(result):
        if min(x,y,im.width-x,im.height-y)<r:
            warnings.append({'number':i+opt.start,'reason':'rim may extend beyond source photo'})
        if f[i,5]<.07 or np.linalg.norm(result[i,:2]-rough[i])>18:
            warnings.append({'number':i+opt.start,'reason':'check fitted centre against original'})
    if len(result)>1:
        dist=cdist(result[:,:2],result[:,:2]);np.fill_diagonal(dist,np.inf)
        for i,v in enumerate(dist.min(axis=1)):
            if v<.75*pitch[i]:warnings.append({'number':i+opt.start,'reason':'unusually close to neighbouring cap'})
    Path(opt.output).write_text(json.dumps({'width':im.width,'height':im.height,'caps':result.tolist(),'warnings':warnings},ensure_ascii=False,indent=2))
    preview(im,result,opt.start,opt.review)
    print(f'{len(result)} caps; {len(warnings)} review flags. Check {opt.review} before publishing.')

if __name__=='__main__':main()
