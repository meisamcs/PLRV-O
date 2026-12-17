import argparse
import ast
import copy
import csv
import inspect
import math
import statistics as st
import textwrap
import time

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

import sgn as b
import lap2 as l

ROOT = Path(__file__).resolve().parent
TIGHT = Path.home()/"plrvo-sgn-tight-accountant-v1"
LAP = Path.home()/"plrvo-lap2-sgn-v1"

D = 26010
MU = .9
DELTA = 1e-5
SEEDS = (2345,3456)
EPS = np.logspace(-2,2,21).tolist()
FAMILIES = ("plrvo","lap2","gaussian")

def source_sha():
    return b.sha(b"".join(
        (ROOT/f).read_bytes()
        for f in ("sgn.py","lap2.py","curve.py")
    ))

# ---------------------------------------------------
# Stable vectorized record-level Poisson accountant
# ---------------------------------------------------

@lru_cache(None)
def weights(q,m):

    j = np.arange(2,m+1,dtype=float)

    logw = np.array([
        math.lgamma(m+1)
        -math.lgamma(int(v)+1)
        -math.lgamma(m-int(v)+1)
        for v in j
    ])

    logw += j*math.log(q)
    logw += (m-j)*math.log1p(-q)

    return j,logw

def rdp(q,T,m,a,lap):

    if a==0:
        return 0.

    j,w = weights(q,m)

    if lap:

        t = a/math.sqrt(D)
        x = (j-1)*t
        y = -j*t

        if x[-1]<20:

            H = D*np.log1p(
                (
                    j*(np.expm1(x)-x)
                    +(j-1)*(np.expm1(y)-y)
                )/(2*j-1)
            )

        else:

            H = D*(
                np.logaddexp(
                    np.log(j)+x,
                    np.log(j-1)+y
                )
                -np.log(2*j-1)
            )

    else:

        H = .5*j*(j-1)*a*a

    H = np.maximum(H,0.)

    with np.errstate(divide="ignore"):
        z = H+np.log(-np.expm1(-H))

    return (
        T*float(
            np.logaddexp(
                0.,np.logaddexp.reduce(w+z)
            )
        )/(m-1)
    )

def conversion(m,delta):

    return (
        math.log1p(-1/m)
        -math.log(m*delta)/(m-1)
    )

@lru_cache(None)
def amplitude(q,T,m,rho,lap):

    lo,hi = 0.,.2

    while rdp(q,T,m,hi,lap)<rho:
        hi *= 2

    for _ in range(48):

        a = (lo+hi)/2

        if rdp(q,T,m,a,lap)<=rho:
            lo = a
        else:
            hi = a

    return lo*(1-1e-9)

def orders(eps):

    # Exact anchor to previous experiments.
    if math.isclose(eps,.1,abs_tol=1e-14):
        return [125]

    c = max(2,125*.1/eps)

    vals = set(range(2,17)) | {
        20,24,32,48,64,96,125,160,
        200,256,384,512,768,1024,
        1536,2048,3072,4096
    }

    vals |= {
        max(2,round(c*f))
        for f in (
            .4,.55,.7,.85,1.,
            1.2,1.5,2.,2.5,3.,4.
        )
    }

    return sorted(
        m for m in vals
        if m<=min(4096,max(64,math.ceil(4*c)))
    )

def calibrate(ref,eps,lap):

    target = eps-max(1e-10,eps*1.1e-6)

    best = None

    for m in orders(eps):

        rho = target-conversion(m,ref["delta"])

        if rho<=0:
            continue

        aa = [
            amplitude(
                p["q"],p["T"],m,
                rho*p["share"],lap
            )
            for p in ref["phases"]
        ]

        score = sum(
            p["T"]*(
                p["lr"]*p["C"]/(p["B"]*a)
            )**2
            for p,a in zip(ref["phases"],aa)
        )

        if best is None or score<best[0]:
            best = (score,m,aa)

    assert best is not None

    return best

# ---------------------------------------------------
# Recover actual privacy amplitude from noise params
# ---------------------------------------------------

def actual_amplitude(p,family,method):

    if family=="gaussian":
        return 1/p["sigma"]

    if family=="lap2":
        return p["C"]/p["b"]

    k,theta,C = p["k"],p["theta"],p["C"]

    if method=="sign":
        return k*theta*C

    assert k>=2

    return (
        (k+1)*theta*C
        *math.sqrt(k/(k+2))
    )

def certificate(cfg,family,method):

    m = cfg["order"]

    # Independent scalar accountant from the
    # already-tested Lap2 implementation.
    rho = sum(
        l.phase_rdp(
            p["q"],p["T"],m,
            actual_amplitude(p,family,method),
            exact=(family=="lap2")
        )
        for p in cfg["phases"]
    )

    return max(0.,rho+conversion(m,cfg["delta"]))

def make_cfg(
    ref,eps,family,method,
    common,exact,policy,
    fractional=False
):

    score,m,aa = (
        exact if family=="lap2" else common
    )

    phases = []

    for i,(r,a) in enumerate(zip(ref["phases"],aa)):

        p = {
            key:r[key]
            for key in (
                "B","C","T","q","share"
            )
        }

        B,C = p["B"],p["C"]

        # Identical public SGN amplitude across families.
        sG = C/(B*common[2][i])

        p.update(
            a=a,
            sG=sG,
            sigma=1/a,
            k=None,
            theta=None,
            b=None,
            raw_sd=None,
            plrv_sd_ratio=None
        )

        p["lr"] = (
            r["lr"]
            if policy=="fixed"
            else r["lr"]*r["sG"]/sG
        )

        if family=="gaussian":

            p["raw_sd"] = C*p["sigma"]/B

        elif family=="lap2":

            p["b"] = C/a
            p["raw_sd"] = math.sqrt(2)*p["b"]/B

        else:

            k = (
                1.5 if fractional and i!=1
                else r["k"]
            )

            if method=="sign":
                factor = k
            else:
                assert k>=2
                factor = (
                    (k+1)*math.sqrt(k/(k+2))
                )

            theta = a/(C*factor)

            p["k"] = k
            p["theta"] = theta

            if k>2:

                p["raw_sd"] = (
                    math.sqrt(2)/
                    (B*theta*math.sqrt((k-1)*(k-2)))
                )

                p["plrv_sd_ratio"] = p["raw_sd"]/sG

        assert p["lr"]>0

        assert math.isclose(
            actual_amplitude(p,family,method),
            a,rel_tol=1e-12
        )

        phases.append(p)

    cfg = dict(
        N=ref["N"],
        epsilon=eps,
        delta=ref["delta"],
        order=m,
        order_grid=orders(eps),
        phases=phases,
        steps=sum(p["T"] for p in phases),
        calibration_objective=score,
        lr_policy=policy,
        fractional=fractional
    )

    cfg["epsilon_bound"] = certificate(
        cfg,family,method
    )

    assert cfg["epsilon_bound"]<=eps

    return cfg

# ---------------------------------------------------
# Unified trainer: same clipping, sampling and CNN
# ---------------------------------------------------

def training(row,x,y,xt,yt,device,micro):

    states = {}
    sizes = {}
    counts = {}

    family = row["family"]
    method = row["method"]

    posterior = method.startswith("posterior_")
    cfg = row["config"]

    p0 = cfg["phases"][0]

    def scale(p):

        if family=="gaussian":
            return p["C"]*p["sigma"]/p["B"]

        if family=="lap2":
            return p["b"]/p["B"]

        return 1/(
            (p["k"]+1)*p["theta"]*p["B"]
        )

    s0 = scale(p0)

    def private_step(g,p,family,method,key):

        g = g.to(torch.float64)

        sizes[key] = g.numel()
        counts[key] = counts.get(key,0)+1

        if family=="plrvo":

            k = torch.tensor(
                p["k"],device=g.device,
                dtype=torch.float64
            )

            rate = torch.tensor(
                1/p["theta"],device=g.device,
                dtype=torch.float64
            )

            u = torch.distributions.Gamma(
                k,rate
            ).sample(g.shape)

            z = torch.distributions.Laplace(
                torch.zeros_like(u),
                u.reciprocal()
            ).sample()

        elif family=="lap2":

            z = torch.distributions.Laplace(
                torch.zeros_like(g),
                torch.full_like(g,p["b"])
            ).sample()

        else:

            z = torch.randn_like(g)*(
                p["C"]*p["sigma"]
            )

        y = (g+z)/p["B"]

        if not torch.isfinite(y).all():
            raise FloatingPointError(
                "Nonfinite perturbation; no resampling"
            )

        if method=="standard":
            return y

        if method=="sign":
            return p["sG"]*torch.sign(y)

        t,m,v = states.get(
            key,(0,torch.zeros_like(y),0.)
        )

        r = y-m
        s = scale(p)

        if method=="posterior_score":

            if family=="plrvo":

                k = p["k"]

                innovation = (
                    s*(k+2)/k*torch.sign(r)
                    /(1+p["B"]*p["theta"]*r.abs())
                )

            elif family=="lap2":

                innovation = s*torch.sign(r)

            else:

                innovation = r

            m = m+(1-MU)*innovation

            states[key] = (t+1,m,v)

            return m/(1-MU)

        assert method=="posterior_mean"

        if family=="plrvo":

            k = p["k"]
            k0 = p0["k"]

            w = (
                (s0/s)**2
                *((k+2)/(k+1))
                /((k0+2)/(k0+1))
                /(1+p["B"]*p["theta"]*r.abs())**2
            )

        else:

            w = (s0/s)**2

        m = MU*m+(1-MU)*w*y
        v = MU*v+(1-MU)*w
        t += 1

        states[key] = (t,m,v)

        return (
            (1-MU**t)/(1-MU)
        )*m/v

    class Patch(ast.NodeTransformer):

        def __init__(self):
            self.calls = 0
            self.momentum = 0

        def visit_Call(self,node):

            self.generic_visit(node)

            if (
                isinstance(node.func,ast.Name)
                and node.func.id=="privatize"
            ):

                assert len(node.args)==4
                assert isinstance(
                    node.args[0],ast.Subscript
                )

                key = copy.deepcopy(
                    node.args[0].slice
                )

                node.func = ast.Name(
                    id="private_step",
                    ctx=ast.Load()
                )

                node.args.append(key)
                self.calls += 1

            if (
                isinstance(node.func,ast.Attribute)
                and node.func.attr=="SGD"
            ):

                for kw in node.keywords:

                    if kw.arg=="momentum":

                        assert isinstance(
                            kw.value,ast.Constant
                        )

                        assert kw.value.value==MU

                        if posterior:
                            kw.value = ast.Constant(0.)

                        self.momentum += 1

            return node

    tree = ast.parse(
        textwrap.dedent(
            inspect.getsource(b.training)
        )
    )

    patch = Patch()
    tree = patch.visit(tree)

    assert patch.calls==1
    assert patch.momentum==1

    ast.fix_missing_locations(tree)

    ns = dict(vars(b))
    ns["private_step"] = private_step

    exec(
        compile(tree,"curve_training","exec"),
        ns
    )

    result = ns["training"](
        row,x,y,xt,yt,device,micro
    )

    assert sum(sizes.values())==D

    assert all(
        n==cfg["steps"]
        for n in counts.values()
    )

    return result

# ---------------------------------------------------
# Freeze the full experimental manifest
# ---------------------------------------------------

def prepare():

    tm = b.read(TIGHT/"manifest.json")
    lm = b.read(LAP/"manifest.json")

    assert tm["source_sha256"]==b.sha(
        (ROOT/"sgn.py").read_bytes()+
        (TIGHT/"tight.py").read_bytes()
    )

    assert lm["source_sha256"]==b.sha(
        (ROOT/"sgn.py").read_bytes()+
        (ROOT/"lap2.py").read_bytes()
    )

    assert tm["data"]==lm["data"]

    refs = {}

    for row in tm["rows"]:

        if (
            row["arm"]=="tight"
            and row["seed"]==2345
            and row["label"] in (
                "global_02","global_10"
            )
        ):
            refs[row["label"]] = row["config"]

    assert len(refs)==2

    rows = []

    for ei,eps in enumerate(EPS):

        print("\nEPSILON",eps,flush=True)

        for geom,ref in sorted(refs.items()):

            common = calibrate(ref,eps,False)
            exact = calibrate(ref,eps,True)

            for family in FAMILIES:

                arms = [
                    ("sign","scaled"),
                    ("standard","fixed"),
                    ("standard","scaled"),
                    ("posterior_mean","scaled")
                ]

                if family!="gaussian":
                    arms.append(
                        ("posterior_score","scaled")
                    )

                for method,policy in arms:

                    cfg = make_cfg(
                        ref,eps,family,method,
                        common,exact,policy
                    )

                    assert cfg["steps"]==5680

                    label = method+"_"+policy

                    for seed in SEEDS:

                        rows.append(dict(
                            id="%02d_%s_%s_%s_%d"%(
                                ei,geom,family,label,seed
                            ),
                            label=label,
                            geometry=geom,
                            family=family,
                            method=method,
                            seed=seed,
                            config=cfg
                        ))

                if (
                    family=="plrvo"
                    and geom=="global_02"
                ):

                    cfg = make_cfg(
                        ref,eps,family,"sign",
                        common,exact,"scaled",
                        fractional=True
                    )

                    for seed in SEEDS:

                        rows.append(dict(
                            id="%02d_fractional_%d"%(
                                ei,seed
                            ),
                            label="fractional_sign",
                            geometry=geom,
                            family=family,
                            method="sign",
                            seed=seed,
                            config=cfg
                        ))

            print(
                geom,
                "G/PLRV ORDER",common[1],
                "LAP2 ORDER",exact[1],
                "AMPLITUDES",
                [round(a,9) for a in common[2]],
                flush=True
            )

    assert len(rows)==1218

    for row in rows:

        cfg = row["config"]

        e = certificate(
            cfg,row["family"],row["method"]
        )

        assert e<=cfg["epsilon"]

    b.write(
        ROOT/"manifest.json",
        dict(
            rows=rows,
            data=tm["data"],
            source_sha256=source_sha()
        ),
        locked=True
    )

    print("ALL 1218 RUNS PRIVACY VERIFIED")

def manifest():

    m = b.read(ROOT/"manifest.json")

    assert m["source_sha256"]==source_sha()

    return m

# ---------------------------------------------------
# Smoke tests
# ---------------------------------------------------

def smoke():

    torch.set_num_threads(2)

    ref = b.calibrate(
        8,.5,DELTA,[
            (4,1.7,4,.0024,2,.5),
            (2,2.5,4,.001,2,.5)
        ]
    )

    common = calibrate(ref,.5,False)
    exact = calibrate(ref,.5,True)

    x = torch.rand(8,1,28,28)
    y = torch.arange(8)

    for family in FAMILIES:

        for method in (
            "standard","sign",
            "posterior_mean","posterior_score"
        ):

            cfg = make_cfg(
                ref,.5,family,method,
                common,exact,"scaled"
            )

            r = training(
                dict(
                    config=cfg,
                    family=family,
                    method=method,
                    seed=7,
                    label="smoke"
                ),
                x,y,x,y,"cpu",2
            )

            assert r["steps"]==4

            print("SMOKE PASS",family,method)

    cfg = make_cfg(
        ref,.5,"plrvo","sign",
        common,exact,"scaled",
        fractional=True
    )

    r = training(
        dict(
            config=cfg,
            family="plrvo",
            method="sign",
            seed=7,
            label="fractional_smoke"
        ),
        x,y,x,y,"cpu",2
    )

    assert r["steps"]==4

    print("FRACTIONAL SMOKE PASS")

# ---------------------------------------------------
# GPU execution
# ---------------------------------------------------

def run(index):

    m = manifest()

    row = m["rows"][index]
    cfg = row["config"]

    out = ROOT/"results"/("%04d.json"%index)

    if out.exists():

        old = b.read(out)

        assert old["row_digest"]==b.digest(row)
        assert old["source_sha256"]==source_sha()
        assert old["data"]==m["data"]

        return

    assert certificate(
        cfg,row["family"],row["method"]
    )<=cfg["epsilon"]

    assert torch.cuda.is_available()

    x,y,xt,yt,hashes = b.dataset(
        Path.home()/"plrvo-mnist-v2/data",
        "screen"
    )

    assert hashes==m["data"]

    start = time.time()

    result = training(
        row,x,y,xt,yt,"cuda",128
    )

    assert result["steps"]==5680
    assert result["evaluation_count"]==5000

    b.write(out,dict(
        row,**result,
        data=hashes,
        source_sha256=source_sha(),
        row_digest=b.digest(row),
        seconds=time.time()-start
    ))

    print(
        "COMPLETED",
        cfg["epsilon"],
        row["family"],
        row["geometry"],
        row["label"],
        result["accuracy"],
        flush=True
    )

# ---------------------------------------------------
# Live privacy-utility report
# ---------------------------------------------------

def report():

    m = manifest()
    groups = {}
    done = 0

    for i,row in enumerate(m["rows"]):

        f = ROOT/"results"/("%04d.json"%i)

        if not f.exists():
            continue

        r = b.read(f)

        assert r["row_digest"]==b.digest(row)
        assert r["source_sha256"]==source_sha()
        assert r["data"]==m["data"]

        key = (
            row["config"]["epsilon"],
            row["family"],
            row["geometry"],
            row["label"]
        )

        groups.setdefault(
            key,{}
        )[row["seed"]] = r["accuracy"]

        done += 1

    print("PROGRESS:",done,"/1218")

    records = []

    for (eps,fam,geom,label),g in groups.items():

        if len(g)!=2:
            continue

        records.append(dict(
            epsilon=eps,
            family=fam,
            geometry=geom,
            method=label,
            accuracy=st.mean(g.values()),
            sd=st.stdev(g.values()),
            seeds=2
        ))

    def save_csv(name,rr):

        if not rr:
            return

        with (ROOT/name).open("w",newline="") as f:

            w = csv.DictWriter(
                f,fieldnames=list(rr[0])
            )

            w.writeheader()
            w.writerows(rr)

    save_csv("curve_all.csv",records)

    bestrows = []

    print(
        "%10s %12s %12s %12s"
        %("EPSILON","PLRV-O","LAP2","GAUSSIAN")
    )

    def best(eps,family):

        rr = [
            r for r in records
            if r["epsilon"]==eps
            and r["family"]==family
        ]

        if not rr:
            return "--"

        w = max(rr,key=lambda r:r["accuracy"])
        bestrows.append(w)

        return "%.3f%%"%w["accuracy"]

    for eps in EPS:

        print(
            "%10.5g %12s %12s %12s"
            %(
                eps,
                best(eps,"plrvo"),
                best(eps,"lap2"),
                best(eps,"gaussian")
            )
        )

    save_csv("curve_best.csv",bestrows)

    print("\nBEST SGN ONLY")

    for eps in EPS:

        rr = [
            r for r in records
            if r["epsilon"]==eps
            and r["method"]=="sign_scaled"
        ]

        if not rr:
            continue

        vals = {}

        for fam in FAMILIES:

            v = [
                r["accuracy"]
                for r in rr
                if r["family"]==fam
            ]

            vals[fam] = max(v) if v else None

        print("%.5g"%eps,vals)

    print("\nDetailed results: curve_all.csv")
    print("Best completed arms: curve_best.csv")

if __name__=="__main__":

    p = argparse.ArgumentParser()

    p.add_argument(
        "action",
        choices=[
            "smoke","prepare","run","report"
        ]
    )

    p.add_argument("--index",type=int)

    args = p.parse_args()

    if args.action=="prepare":
        prepare()

    elif args.action=="smoke":
        smoke()

    elif args.action=="run":
        run(args.index)

    else:
        report()
