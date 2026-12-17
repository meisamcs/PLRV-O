import argparse
import gzip
import hashlib
import json
import math
import os
import statistics as st
import struct
import time
from pathlib import Path
from functools import lru_cache

import numpy as np
import torch
# NumPy-only calibration: no SciPy dependency.
gammaln = np.vectorize(math.lgamma, otypes=[float])

def logsumexp(x):
    x = np.asarray(x,dtype=np.float64)
    h = float(np.max(x))
    if not math.isfinite(h):
        return h
    return h + math.log(float(np.exp(x-h).sum()))

def brentq(f,lo,hi,xtol=1e-14):
    assert f(lo)<=0<=f(hi)
    for _ in range(100):
        mid = (lo+hi)/2
        if f(mid)<=0:
            lo = mid
        else:
            hi = mid
        if hi-lo<=xtol:
            break
    return lo


N=55000
D=26010
FAMILIES=("plrvo","gaussian")
METHODS=("standard","sign","tanh1","tanh2")
ROOT=Path(__file__).resolve().parent

@lru_cache(maxsize=128)
def grid(q,m):
    j=np.arange(m+1,dtype=np.float64)
    if q==1:
        w=np.full(m+1,-np.inf)
        w[-1]=0
    else:
        w=(gammaln(m+1)-gammaln(j+1)
           -gammaln(m-j+1)+j*math.log(q)
           +(m-j)*math.log1p(-q))
        w-=logsumexp(w)
    return w,j*(j-1)/2

def rdp(a,q,T,m):
    w,h=grid(float(q),int(m))
    return T*max(0.,float(logsumexp(w+h*a*a)))/(m-1)

def conversion(m,delta):
    return math.log1p(-1/m)-math.log(m*delta)/(m-1)

def certificate(phases,m,delta):
    return max(0.,conversion(m,delta)+sum(
        rdp((p["k"]+1)*p["theta"]*p["C"],
            p["q"],p["T"],m) for p in phases))

@lru_cache(maxsize=2048)
def amplitude(q,T,m,cost):
    hi=.2
    while rdp(hi,q,T,m)<cost:
        hi*=2
    return brentq(
        lambda a:rdp(a,q,T,m)-cost,
        0.,hi,xtol=1e-14)*(1-1e-9)

def calibrate(N,epsilon,delta,spec,order=None):
    assert math.isclose(
        sum(s[-1] for s in spec),1.,abs_tol=1e-12)
    target=epsilon-max(1e-10,epsilon*1.1e-6)

    if order is not None:
        orders=[order]
    elif epsilon==.1 and delta==1e-5:
        orders=[125]
    else:
        center=max(2,math.ceil(125*.1/epsilon))
        orders=sorted(set(max(2,round(center*x))
            for x in (.25,.4,.55,.7,.85,1,1.2,1.5,2,2.5,3,4)))

    best=None

    for m in orders:
        budget=target-conversion(m,delta)
        if budget<=0:
            continue

        phases=[]
        objective=0.

        for B,C,k,lr,T,share in spec:
            a=amplitude(B/N,T,m,budget*share)
            theta=a/((k+1)*C)
            sG=C/(B*a)
            objective+=T*(lr*sG)**2

            phases.append(dict(
                B=int(B),C=C,k=k,lr=lr,T=int(T),
                q=B/N,share=share,a=a,theta=theta,
                sigma=1/a,sG=sG,
                plrv_sd_ratio=math.sqrt(2)*(k+1)/
                    math.sqrt((k-1)*(k-2))
            ))

        eps=certificate(phases,m,delta)
        assert eps<=epsilon

        cfg=dict(
            N=N,epsilon=epsilon,delta=delta,
            order=m,epsilon_bound=eps,
            steps=sum(p["T"] for p in phases),
            phases=phases,
            calibration_objective=objective,
            order_grid=orders
        )

        if best is None or objective<best["calibration_objective"]:
            best=cfg

    assert best is not None
    return best

def alternating(
    N=55000,
    Blarge=800,Bsmall=256,
    Clarge=1.7,Csmall=2.5,
    klarge=100000,ksmall=1000,
    lrlarge=.0024,lrsmall=.0052,
    share=.95,epochs=10
):
    large=(Blarge,Clarge,klarge,lrlarge,
           epochs*math.ceil(N/Blarge),(1-share)/2)
    small=(Bsmall,Csmall,ksmall,lrsmall,
           epochs*math.ceil(N/Bsmall),share/2)
    return [large,small,large,small]

def transform(y,p,method):
    s=p["sG"]

    if method=="standard":
        return y

    if method=="sign":
        return s*torch.sign(y)

    if method.startswith("tanh"):
        tau=float(method[4:])*s
        return tau*torch.tanh(y/tau)

    if method=="score":
        return s*torch.sign(y)/(1+p["B"]*p["theta"]*y.abs())

    raise ValueError(method)

def privatize(clipped_sum,p,family,method):
    g=clipped_sum.to(torch.float64)

    if family=="plrvo":
        k=torch.tensor(
            p["k"],device=g.device,dtype=torch.float64)
        rate=torch.tensor(
            1/p["theta"],device=g.device,dtype=torch.float64)

        u=torch.distributions.Gamma(k,rate).sample(g.shape)

        z=torch.distributions.Laplace(
            torch.zeros_like(u),u.reciprocal()
        ).sample()

    elif family=="gaussian":
        z=torch.randn_like(g)*(p["C"]*p["sigma"])

    else:
        raise ValueError(family)

    y=(g+z)/p["B"]

    if not torch.isfinite(y).all():
        raise FloatingPointError("Nonfinite noisy gradient")

    return transform(y,p,method)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def digest(x):
    return sha(json.dumps(
        x,sort_keys=True,separators=(",",":"),
        allow_nan=False).encode())

def source_sha():
    return sha(Path(__file__).read_bytes())

def read(p):
    return json.loads(p.read_text())

def write(p,x,locked=False):
    p.parent.mkdir(parents=True,exist_ok=True)

    if p.exists() and locked:
        assert read(p)==x,"Existing frozen manifest differs"
        return

    q=p.with_name(p.name+".tmp."+str(os.getpid()))
    q.write_text(json.dumps(x,indent=2,allow_nan=False))
    q.replace(p)

def make_screen():
    out={}

    def add(spec,method,label,fams=FAMILIES):
        cfg=calibrate(N,.1,1e-5,spec)

        for family in fams:
            phases=[
                {k:p[k] for k in ("B","C","lr","T","a","q")}
                | ({"k":p["k"],"theta":p["theta"]}
                   if family=="plrvo" else {})
                for p in cfg["phases"]
            ]

            rid=digest(dict(
                family=family,method=method,
                epsilon=.1,delta=1e-5,N=N,
                phases=phases,order=cfg["order"]
            ))[:20]

            out.setdefault(rid,dict(
                id=rid,family=family,method=method,
                label=label,config=cfg
            ))

    for mult in (.5,1.,2.):
        spec=alternating(
            lrlarge=.0024*mult,
            lrsmall=.0052*mult
        )

        for method in METHODS:
            add(spec,method,"reference LR x"+str(mult))

    for k in (20,100,100000):
        for mult in (1.,2.):
            add(alternating(
                ksmall=k,
                lrlarge=.0024*mult,
                lrsmall=.0052*mult
            ),"sign",f"k256={k}, LR x{mult}",("plrvo",))

    return [
        dict(c,seed=s)
        for c in out.values()
        for s in (2345,3456)
    ]

def raw_file(root,name):
    for directory in (root,root/"MNIST"/"raw",root/"raw"):
        for suffix in ("",".gz"):
            p=directory/(name+suffix)

            if p.is_file():
                return gzip.open(p,"rb").read() if suffix else p.read_bytes()

    raise FileNotFoundError(str(root/name))

def dataset(root,stage="screen"):
    hashes={}

    def load(prefix):
        a=raw_file(root,prefix+"-images-idx3-ubyte")
        b=raw_file(root,prefix+"-labels-idx1-ubyte")

        magic,n,h,w=struct.unpack(">IIII",a[:16])
        lm,ln=struct.unpack(">II",b[:8])

        assert magic==2051 and lm==2049
        assert n==ln and h==w==28
        assert len(a)==16+n*784 and len(b)==8+n

        hashes[prefix+"_images"]=sha(a)
        hashes[prefix+"_labels"]=sha(b)

        x=torch.from_numpy(
            np.frombuffer(a[16:],dtype=np.uint8)
            .copy().reshape(n,1,28,28)
        ).float()/255.

        y=torch.from_numpy(
            np.frombuffer(b[8:],dtype=np.uint8).copy()
        ).long()

        return x,y

    x,y=load("train")
    assert len(x)==60000

    perm=torch.randperm(
        60000,generator=torch.Generator().manual_seed(20261205)
    )

    ti,vi=perm[:N],perm[N:]

    hashes["train_indices"]=sha(ti.numpy().tobytes())
    hashes["val_indices"]=sha(vi.numpy().tobytes())

    if stage=="final":
        xt,yt=load("t10k")
        assert len(xt)==10000
    else:
        xt,yt=x[vi],y[vi]

    return x[ti],y[ti],xt,yt,hashes

def model():
    from torch import nn

    return nn.Sequential(
        nn.Conv2d(1,16,8,stride=2,padding=2),
        nn.Tanh(),
        nn.MaxPool2d(2,1),
        nn.Conv2d(16,32,4,stride=2),
        nn.Tanh(),
        nn.MaxPool2d(2,1),
        nn.Flatten(),
        nn.Linear(512,32),
        nn.Tanh(),
        nn.Linear(32,10)
    )

def training(row,x,y,xt,yt,device,micro):
    from torch import nn
    from torch.func import functional_call,grad,vmap

    torch.manual_seed(row["seed"])
    net=model().to(device)

    assert sum(p.numel() for p in net.parameters())==D

    x,y,xt,yt=[v.to(device) for v in (x,y,xt,yt)]
    params=dict(net.named_parameters())

    opt=torch.optim.SGD(
        net.parameters(),
        lr=row["config"]["phases"][0]["lr"],
        momentum=.9
    )

    sampler=torch.Generator(device=device).manual_seed(
        row["seed"]+100000
    )

    torch.manual_seed(row["seed"]+200000)

    def loss(p,xx,yy):
        return nn.functional.cross_entropy(
            functional_call(net,p,(xx.unsqueeze(0),)),
            yy.unsqueeze(0)
        )

    pg=vmap(grad(loss),in_dims=(None,0,0))
    steps=0

    for phase,p in enumerate(row["config"]["phases"],1):

        B,C=p["B"],p["C"]
        assert p["q"]==B/len(x)

        opt.param_groups[0]["lr"]=p["lr"]

        print(
            "PHASE",phase,"B",B,"C",C,
            "LR",p["lr"],"k",p["k"],
            "theta",p["theta"],
            "steps",p["T"],flush=True
        )

        for t in range(p["T"]):

            ids=(
                torch.rand(
                    len(x),device=device,generator=sampler
                )<p["q"]
            ).nonzero().flatten()

            sums={
                n:torch.zeros_like(v,dtype=torch.float64)
                for n,v in params.items()
            }

            for chunk in ids.split(micro):

                if chunk.numel()==0:
                    continue

                gs=pg(params,x[chunk],y[chunk])

                with torch.no_grad():

                    norms=sum(
                        g.reshape(len(chunk),-1)
                        .double().square().sum(1)
                        for g in gs.values()
                    ).sqrt()

                    factors=(
                        C/norms.clamp_min(1e-30)
                    ).clamp_max(1.)

                    for n,g in gs.items():
                        sums[n].add_(
                            torch.einsum(
                                "i,i...->...",factors,g.double()
                            )
                        )

            with torch.no_grad():

                for n,v in params.items():

                    v.grad=privatize(
                        sums[n],p,row["family"],row["method"]
                    ).to(v.dtype)

            opt.step()
            opt.zero_grad(set_to_none=True)
            steps+=1

            if (t+1)%200==0:
                print(
                    "PHASE",phase,"STEP",t+1,
                    "/",p["T"],flush=True
                )

    assert steps==row["config"]["steps"]

    with torch.no_grad():

        assert all(
            torch.isfinite(v).all() for v in params.values()
        )

        net.eval()

        pred=torch.cat([
            net(v).argmax(1) for v in xt.split(512)
        ])

        correct=int((pred==yt).sum())

    return dict(
        accuracy=100*correct/len(yt),
        correct=correct,
        evaluation_count=len(yt),
        steps=steps
    )

def smoke(device):

    torch.set_num_threads(2)

    cfg=calibrate(N,.1,1e-5,alternating())

    assert cfg["steps"]==5680
    assert cfg["order"]==125

    assert math.isclose(
        cfg["phases"][0]["theta"],
        7.162202079084664e-8,rel_tol=1e-8
    )

    assert math.isclose(
        cfg["phases"][1]["theta"],
        3.737534990899302e-5,rel_tol=1e-8
    )

    torch.manual_seed(3)

    x=torch.rand(8,1,28,28)
    y=torch.arange(8)%10

    cfg=calibrate(8,.5,1e-5,[
        (4,1.7,1000,.0024,2,.05),
        (2,2.5,20,.0052,2,.95)
    ])

    for family in FAMILIES:

        for method in ("standard","sign","tanh1"):

            row=dict(
                config=cfg,family=family,
                method=method,seed=7
            )

            r=training(row,x,y,x,y,device,2)

            assert r["steps"]==4

    print("SMOKE TEST PASS",flush=True)

def main():

    p=argparse.ArgumentParser()

    p.add_argument("action",choices=(
        "prepare","smoke","data-check","run","report"
    ))

    p.add_argument("--device",default="cuda")
    p.add_argument("--index",type=int)
    p.add_argument("--micro",type=int,default=128)

    a=p.parse_args()

    data=Path.home()/"plrvo-mnist-v2/data"
    manifest=ROOT/"manifest.json"

    if a.action=="smoke":
        return smoke(a.device)

    if a.action=="data-check":
        print(dataset(data,"final")[-1])
        return

    if a.action=="prepare":

        rows=make_screen()

        assert len(rows)==60

        for r in rows:
            c=r["config"]
            assert c["steps"]==5680
            assert certificate(
                c["phases"],c["order"],c["delta"]
            )<=.1

        write(manifest,dict(
            source_sha256=source_sha(),rows=rows
        ),locked=True)

        print("ALL 60 CONFIGURATIONS VERIFIED")
        return

    m=read(manifest)

    assert m["source_sha256"]==source_sha()

    if a.action=="run":

        assert 0<=a.index<len(m["rows"])

        row=m["rows"][a.index]
        out=ROOT/"results"/f"{a.index:03d}.json"

        if out.exists():
            assert read(out)["row_digest"]==digest(row)
            return

        assert torch.cuda.is_available()

        x,y,xt,yt,hashes=dataset(data)

        start=time.monotonic()

        r=training(
            row,x,y,xt,yt,a.device,a.micro
        )

        write(out,dict(
            row,**r,data=hashes,
            row_digest=digest(row),
            source_sha256=source_sha(),
            seconds=time.monotonic()-start
        ))

        print(
            "COMPLETED",row["family"],row["method"],
            row["label"],row["seed"],
            r["accuracy"],flush=True
        )

        return

    groups={}
    count=0
    fingerprints=set()

    for i,row in enumerate(m["rows"]):

        group=groups.setdefault(row["id"],[row,{}])

        out=ROOT/"results"/f"{i:03d}.json"

        if out.exists():

            r=read(out)

            assert r["row_digest"]==digest(row)
            assert r["source_sha256"]==source_sha()
            assert r["steps"]==row["config"]["steps"]

            group[1][r["seed"]]=r["accuracy"]
            fingerprints.add(digest(r["data"]))
            count+=1

    assert len(fingerprints)<=1

    rank=[]

    for row,values in groups.values():

        v=list(values.values())
        mean=st.mean(v) if v else None
        sd=st.stdev(v) if len(v)==2 else None

        msg="--" if mean is None else f"{mean:.3f}%"
        sdmsg="--" if sd is None else f"{sd:.3f}"

        print(
            f"{row['family']:8} "
            f"{row['method']:9} "
            f"{row['label']:28} "
            f"{msg:>8} SD={sdmsg:>6} {len(v)}/2"
        )

        if len(v)==2:
            rank.append((
                mean,row["family"],
                row["method"],row["label"]
            ))

    print(f"\nPROGRESS: {count}/60")

    print("\nRANKING:")

    for r in sorted(rank,reverse=True):
        print(r)

if __name__=="__main__":
    main()
