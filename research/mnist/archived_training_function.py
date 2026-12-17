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
