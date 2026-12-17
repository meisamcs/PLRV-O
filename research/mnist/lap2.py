import argparse
import ast
import copy
import inspect
import math
import statistics as st
import textwrap
import time
from pathlib import Path

import torch
import sgn as b

ROOT = Path(__file__).resolve().parent
TIGHT = Path.home()/"plrvo-sgn-tight-accountant-v1"
NEAR = Path.home()/"plrvo-sgn-near-winner-v1"

D = 26010
SEEDS = (2345,3456)
MU = .9

def source_sha():
    return b.sha(
        (ROOT/"sgn.py").read_bytes()+
        Path(__file__).read_bytes()
    )

def moment(j,a,exact=True):

    if j<2:
        return 0.

    if not exact:
        return .5*j*(j-1)*a*a

    t = a/math.sqrt(D)

    x = (j-1)*t
    y = -j*t

    v = (
        j*(math.expm1(x)-x)
        +(j-1)*(math.expm1(y)-y)
    )/(2*j-1)

    return D*math.log1p(v)

def phase_rdp(q,T,m,a,exact=True):

    terms = []

    for j in range(2,m+1):

        H = moment(j,a,exact)

        if H<=0:
            continue

        z = (
            math.log(math.expm1(H))
            if H<40 else
            H+math.log1p(-math.exp(-H))
        )

        terms.append(
            math.lgamma(m+1)
            -math.lgamma(j+1)
            -math.lgamma(m-j+1)
            +j*math.log(q)
            +(m-j)*math.log1p(-q)
            +z
        )

    if not terms:
        return 0.

    z = max(terms)

    v = z+math.log(
        math.fsum(
            math.exp(t-z) for t in terms
        )
    )

    L = (
        math.log1p(math.exp(v))
        if v<40 else
        v+math.log1p(math.exp(-v))
    )

    return T*L/(m-1)

def certificate(cfg):

    m = cfg["order"]

    rho = sum(
        phase_rdp(
            p["q"],p["T"],m,
            p["C"]/p["b"]
        )
        for p in cfg["phases"]
    )

    return max(
        0.,
        rho+math.log1p(-1/m)
        -math.log(m*cfg["delta"])/(m-1)
    )

def recalibrate(reference):

    cfg = copy.deepcopy(reference)
    m = cfg["order"]

    for p in cfg["phases"]:

        old_a = p["a"]

        target = phase_rdp(
            p["q"],p["T"],m,
            old_a,False
        )

        lo = old_a
        hi = 2*old_a

        while phase_rdp(
            p["q"],p["T"],m,hi
        )<target:

            hi *= 2

        for _ in range(65):

            a = (lo+hi)/2

            if phase_rdp(
                p["q"],p["T"],m,a
            )<=target:

                lo = a
            else:
                hi = a

        # Numerical safety margin.
        a = lo*(1-1e-10)

        p["reference_k"] = p["k"]
        p["reference_theta"] = p["theta"]

        p["k"] = None
        p["theta"] = None

        p["b"] = p["C"]/a
        p["a"] = a
        p["sigma"] = 1/a

        p["laplace_sd"] = (
            math.sqrt(2)*p["b"]/p["B"]
        )

        p["plrv_sd_ratio"] = None

        assert p["b"]>0

    cfg["accountant"] = "lap2_exact_base"
    cfg["epsilon_bound"] = certificate(cfg)

    assert cfg["epsilon_bound"]<=cfg["epsilon"]

    for p,r in zip(
        cfg["phases"],reference["phases"]
    ):

        for key in (
            "B","C","lr","T","q","share","sG"
        ):
            assert p[key]==r[key]

    return cfg

def verified_manifest(root,script):

    m = b.read(root/"manifest.json")

    expected = b.sha(
        (ROOT/"sgn.py").read_bytes()+
        (root/script).read_bytes()
    )

    assert m["source_sha256"]==expected

    return m

def prepare():

    tm = verified_manifest(TIGHT,"tight.py")
    nm = verified_manifest(NEAR,"near.py")

    assert tm["data"]==nm["data"]

    designs = {}
    controls = {}

    def collect(root,m,predicate):

        for i,r in enumerate(m["rows"]):

            if not predicate(r):
                continue

            label = r["label"]

            designs.setdefault(label,r["config"])
            assert designs[label]==r["config"]

            f = root/"results"/("%04d.json"%i)

            if f.exists():

                z = b.read(f)

                assert z["row_digest"]==b.digest(r)
                assert z["source_sha256"]==m["source_sha256"]
                assert z["data"]==m["data"]

                controls.setdefault(
                    label,{}
                ).setdefault(
                    "plrvo",{}
                )[r["seed"]] = z["accuracy"]

    collect(
        TIGHT,tm,
        lambda r:
            r["arm"]=="tight"
            and (
                r["label"].startswith("global_")
                or r["label"] in (
                    "local_00","local_05",
                    "local_06","local_07"
                )
            )
    )

    collect(
        NEAR,nm,
        lambda r:r["group"]=="batch"
    )

    assert len(designs)==40

    for r in tm["legacy"]:

        if (
            r["label"] in designs
            and r["arm"].startswith("gaussian_")
        ):

            controls.setdefault(
                r["label"],{}
            ).setdefault(
                r["arm"],{}
            )[r["seed"]] = r["accuracy"]

    extra = {
        "global_02",
        "global_10",
        "global_13",
        "batch_03",
        "batch_11"
    }

    rows = []

    for label,ref in designs.items():

        cfg = recalibrate(ref)

        assert cfg["steps"]==5680
        assert certificate(cfg)<=.1

        methods = ["sign"]

        if label in extra:
            methods += [
                "standard",
                "posterior_mean",
                "posterior_score"
            ]

        for method in methods:

            for seed in SEEDS:

                rows.append(dict(
                    id=label+"_"+method,
                    label=label,
                    family="lap2",
                    method=method,
                    seed=seed,
                    config=cfg
                ))

        print(
            label,
            "EPS",cfg["epsilon_bound"],
            "B",[
                p["B"] for p in cfg["phases"]
            ],
            "LAP2 SCALE",[
                p["b"] for p in cfg["phases"]
            ]
        )

    assert len(rows)==110

    b.write(
        ROOT/"manifest.json",
        dict(
            rows=rows,
            controls=controls,
            data=tm["data"],
            source_sha256=source_sha()
        ),
        locked=True
    )

    print("ALL 110 LAP2 RUNS VERIFIED")

def training(row,x,y,xt,yt,device,micro):

    states = {}
    sizes = {}
    counts = {}

    cfg = row["config"]
    s0 = (
        cfg["phases"][0]["b"]/
        cfg["phases"][0]["B"]
    )

    posterior = row["method"].startswith(
        "posterior_"
    )

    def private_step(g,p,family,method,key):

        assert family=="lap2"

        g = g.to(torch.float64)

        sizes[key] = g.numel()
        counts[key] = counts.get(key,0)+1

        z = torch.distributions.Laplace(
            torch.zeros_like(g),
            torch.full_like(g,p["b"])
        ).sample()

        y = (g+z)/p["B"]

        assert torch.isfinite(y).all()

        if method=="standard":
            return y

        if method=="sign":
            return p["sG"]*torch.sign(y)

        s = p["b"]/p["B"]

        t,m,v = states.get(
            key,(0,torch.zeros_like(y),0.)
        )

        if method=="posterior_score":

            # Fisher-normalized Laplace score.
            m = m+(1-MU)*s*torch.sign(y-m)

            states[key] = (t+1,m,v)

            return m/(1-MU)

        assert method=="posterior_mean"

        # Fixed-scale Laplace precision weighting.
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
        compile(tree,"lap2_training","exec"),
        ns
    )

    result = ns["training"](
        row,x,y,xt,yt,device,micro
    )

    assert sum(sizes.values())==D
    assert len(counts)==8

    assert all(
        n==cfg["steps"]
        for n in counts.values()
    )

    return result

def smoke():

    torch.set_num_threads(2)

    cfg = b.calibrate(
        8,.5,1e-5,[
            (4,1.7,4,.0024,2,.5),
            (2,2.5,4,.001,2,.5)
        ]
    )

    cfg = recalibrate(cfg)

    x = torch.rand(8,1,28,28)
    y = torch.arange(8)

    for method in (
        "standard","sign",
        "posterior_mean","posterior_score"
    ):

        r = training(
            dict(
                config=cfg,
                family="lap2",
                method=method,
                seed=7,
                label="smoke"
            ),
            x,y,x,y,"cpu",2
        )

        assert r["steps"]==4

        print("SMOKE PASS",method)

def manifest():

    m = b.read(ROOT/"manifest.json")

    assert m["source_sha256"]==source_sha()

    return m

def run(index):

    m = manifest()
    row = m["rows"][index]

    out = ROOT/"results"/("%04d.json"%index)

    if out.exists():
        assert b.read(out)["row_digest"]==b.digest(row)
        return

    assert certificate(row["config"])<=.1
    assert torch.cuda.is_available()

    x,y,xt,yt,hashes = b.dataset(
        Path.home()/"plrvo-mnist-v2/data",
        "screen"
    )

    assert hashes==m["data"]

    start = time.time()

    r = training(
        row,x,y,xt,yt,"cuda",128
    )

    assert r["steps"]==5680
    assert r["evaluation_count"]==5000

    b.write(out,dict(
        row,**r,
        data=hashes,
        source_sha256=source_sha(),
        row_digest=b.digest(row),
        seconds=time.time()-start
    ))

    print(
        "COMPLETED",row["label"],
        row["method"],row["seed"],
        r["accuracy"]
    )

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

        groups.setdefault(
            (row["label"],row["method"]),{}
        )[row["seed"]] = r["accuracy"]

        done += 1

    print("PROGRESS:",done,"/110")

    def fmt(x):
        return "--" if x is None else "%.3f"%x

    ranked = []

    for (label,method),g in groups.items():

        if len(g)!=2:
            continue

        acc = st.mean(g.values())
        sd = st.stdev(g.values())

        c = m["controls"].get(label,{})

        plrv = c.get("plrvo",{})

        p = (
            st.mean(plrv.values())
            if len(plrv)==2 else None
        )

        gs = [
            st.mean(v.values())
            for k,v in c.items()
            if k.startswith("gaussian_")
            and len(v)==2
        ]

        gauss = max(gs) if gs else None

        ranked.append((
            acc,label,method,sd,p,gauss
        ))

    print(
        "LAP2     SD     CONFIG       "
        "METHOD            PLRV-O   GAUSSIAN"
    )

    for a,l,method,s,p,g in sorted(
        ranked,reverse=True
    ):

        print(
            "%6.3f%% %5.3f %-12s %-17s %8s %8s"
            %(a,s,l,method,fmt(p),fmt(g))
        )

    print("\nBEST BY METHOD")

    for method in (
        "sign","standard",
        "posterior_mean","posterior_score"
    ):

        rs = [
            r for r in ranked if r[2]==method
        ]

        if rs:
            print(method,max(rs))

    print("\nPLRV-O RECORD: 92.00%")
    print("GAUSSIAN RECORD: 92.40%")

if __name__=="__main__":

    p = argparse.ArgumentParser()

    p.add_argument(
        "action",
        choices=["prepare","smoke","run","report"]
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
