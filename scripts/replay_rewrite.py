"""Recompute fixed-score rankings using NumPy and the original training judgments."""
import argparse
import csv
import math
from pathlib import Path
from itertools import permutations

import numpy as np

MODELS = ["7b", "lab", "dense", "glimmer"]
BACKENDS = ["clap", "msa", "peav", "caption"]


def evaluate(scores, grades):
    ranks = np.argsort(-scores, axis=1)[:, :10]
    return np.array([sum(float(row[j])/math.log2(k+2) for k, j in enumerate(rank)) /
                     (sum(v/math.log2(k+2) for k, v in enumerate(sorted(row, reverse=True)[:10])) or 1)
                     for row, rank in zip(grades, ranks, strict=True)])


def compare(a,b):
    delta = b-a
    rng = np.random.default_rng(20261219)
    null = (rng.choice([-1.,1.], (10000,len(a)))*delta).mean(axis=1)
    lo,hi = np.percentile(delta[rng.integers(len(a),size=(10000,len(a)))].mean(axis=1),[2.5,97.5])
    return dict(before=a.mean(), after=b.mean(), delta=delta.mean(), low=lo, high=hi,
                p=(1+(abs(null)>=abs(delta.mean())-1e-12).sum())/10001,
                win=int((delta>0).sum()), loss=int((delta<0).sum()))


def write(path, rows):
    with path.open("w",newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run(folder, audio, dest):
    import json
    with (audio/"train/queries.jsonl").open() as f:
        queries = [json.loads(line)["query_id"] for line in f]
    with (audio/"corpus.csv").open() as f:
        clips = [row["sound_id"] for row in csv.DictReader(f)]
    ix = {q:i for i,q in enumerate(queries)}
    pos = {s:i for i,s in enumerate(clips)}
    if len(ix)!=279 or len(pos)!=2239 or len(ix)!=len(queries) or len(pos)!=len(clips):
        raise ValueError("Unexpected corpus")
    grades = np.zeros((len(ix),len(pos)),dtype=int)
    seen = set()
    with (audio/"train/qrels.csv").open() as f:
        for r in csv.DictReader(f):
            q,s = r["query_id"],r["sound_id"]
            grade = int(r["relevance"])
            if (q,s) in seen or q not in ix or s not in pos or grade not in (0,1,2):
                raise ValueError(f"Invalid or duplicate judgment {q}/{s}")
            seen.add((q,s))
            grades[ix[q],pos[s]] = grade
    if len(seen)!=2305 or {q for q,_ in seen}!=set(ix):
        raise ValueError("Incomplete training judgments")
    dest.mkdir(exist_ok=True,parents=True)
    means, paired, rescue, groups = [], [], [], []
    reference = None
    required = {"original",*MODELS,"lab_extract","lab_C","lab_D","lab_repair","lab_mask",
                *(m+"_first" for m in MODELS)}
    singles = {m+"_single" for m in MODELS}
    for backend in BACKENDS:
        with np.load(folder/f"{backend}.npz", allow_pickle=False) as z:
            if z["query_id"].tolist()!=queries or z["sound_id"].tolist()!=clips:
                raise ValueError("Row or column order changed")
            levels = z["group"]
            matrices = {k:z[k] for k in z.files if k not in ("query_id","sound_id","group")}
        if levels.shape!=(len(queries),) or [int(sum(levels==k)) for k in ("K0","K1","K2","K3")]!=[158,65,38,18]:
            raise ValueError("Unexpected query groups")
        if set(matrices) not in (required, required | singles):
            raise ValueError(f"Incomplete or unknown score variants in {backend}")
        if reference is None:
            reference = (levels.tolist(), set(matrices))
        elif reference != (levels.tolist(), set(matrices)):
            raise ValueError("Mismatched groups or score variants across retrievers")
        for k,m in matrices.items():
            if m.shape!=grades.shape or not np.isfinite(m).all():
                raise ValueError(k)
        post = matrices.pop("original")
        original = evaluate(post,grades)
        rows = [dict(query_id=q,group=g,original=v) for q,g,v in zip(queries,levels,original,strict=True)]
        for alpha in (0.,.25,.5,.75,1.):
            scores = {"original":original}
            for m,x in matrices.items():
                if alpha!=.5 and m.endswith(("_repair","_first","_single","_mask")):
                    continue
                y = evaluate((1-alpha)*post+alpha*x,grades) if alpha else original
                if m=="lab_mask":
                    y[levels!="K2"]=np.nan
                scores[m] = y
                if alpha==.5:
                    for row, v in zip(rows,y,strict=True):
                        row[m] = v
            means.append(dict(backend=backend,alpha=alpha,**{m:np.nanmean(v) for m,v in scores.items()}))
            pairs = [("lab_C","lab_D"),("lab_extract","lab_C"),("original","lab")]
            if alpha==.5:
                pairs += [(m,k) for m in MODELS for k in [m+"_first",m+"_single"] if k in scores]
                pairs += [("lab","lab_repair"),("lab","lab_mask")]
                for a,b in permutations(MODELS,2):
                    loss = scores[a]<original
                    recovered = loss & (scores[b]>=original)
                    rescue.append(dict(backend=backend,source=a,other=b,loss=loss.sum(),
                                       restored=recovered.sum(),score_corr=np.corrcoef(scores[a],scores[b])[0,1],
                                       gain_corr=np.corrcoef(scores[a]-original,scores[b]-original)[0,1]))
                for g in ["all",*sorted(set(levels))]:
                    mask = np.ones(len(ix),bool) if g=="all" else levels==g
                    sub = [scores[m][mask] for m in MODELS]
                    groups.append(dict(backend=backend,group=g,n=mask.sum(),
                                       all_drop=(np.max(sub,axis=0)<original[mask]).sum(),
                                       all_zero=(np.max(sub,axis=0)==0).sum(),
                                       **compare(original[mask],scores["lab"][mask])))
            for a,b in pairs:
                valid = np.isfinite(scores[b])
                paired.append(dict(backend=backend,alpha=alpha,baseline=a,variant=b,n=valid.sum(),
                                   **compare(scores[a][valid],scores[b][valid])))
        write(dest/f"{backend}_per_query.csv",rows)
        print(backend,"complete",flush=True)
    columns = next(row for row in means if row["alpha"]==.5)
    write(dest/"sensitivity.csv",[{k:r.get(k,"") for k in columns} for r in means])
    # One family per contrast across encoders and positive weights.
    for variant in {r["variant"] for r in paired}:
        family = sorted((r for r in paired if r["variant"]==variant and r["alpha"]>0),
                        key=lambda r:r["p"])
        adjusted = 0.
        for i,r in enumerate(family):
            adjusted = max(adjusted, min(1.,r["p"]*(len(family)-i)))
            r["holm_p"] = adjusted
    for r in paired:
        r.setdefault("holm_p","")
    write(dest/"paired.csv",paired)
    write(dest/"complementarity.csv",rescue)
    write(dest/"groups.csv",groups)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",type=Path,default=Path("runs/rewrite_study/followup/inputs"))
    p.add_argument("--audio",type=Path,default=Path("data/audio"))
    p.add_argument("--out",type=Path,default=Path("runs/rewrite_study/followup/results"))
    args=p.parse_args()
    run(args.inputs,args.audio,args.out)
