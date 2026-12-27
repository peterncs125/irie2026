"""Regenerate numeric LaTeX rows from training metrics, with no model calls."""
from pathlib import Path
import csv
import json
from statistics import mean
from argparse import ArgumentParser

def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(file):
    with file.open() as f:
        rows=list(csv.DictReader(f))
    data={r["query_id"]:r for r in rows}
    require(len(data)==len(rows)==279 and all(data), f"Invalid query IDs in {file}")
    for q,row in data.items():
        for key,value in row.items():
            if key=="lab_mask" and row.get("group") in ("K0","K1","K3") and value=="nan":
                continue  # replay only computes masked scores on named references
            if key not in ("group","query_id","fold") and value!="":
                require(value is not None and 0 <= float(value) <= 1, f"{file}: {q}/{key} invalid nDCG")
    return data

def fmt(x):
    return f"{x:.4f}".lstrip("0")

def delta(x):
    return "$"+f"{x:+.3f}".replace("0.",".")+"$"

def table(name, rows):
    return "\\newcommand{\\"+name+"}{%\n" + "\n".join(
        r"\midrule" if not row else " & ".join(map(str,row))+r" \\" for row in rows) + "\n}\n"

def main(root, output):
    study=root/"rewrite_study"
    m=study/"mechanisms"
    meta=json.loads((m/"groups.json").read_text())
    full=list(meta["levels"])
    panel=meta["panel"]
    groups=[[q for q in full if meta["levels"][q]==k] for k in ("K0","K1","K2","K3")]
    require(list(map(len,groups))==[158,65,38,18], "Unexpected group sizes")
    require(len(panel)==len(set(panel))==112 and
            [len(set(panel)&set(g)) for g in groups]==[28,28,38,18], "Unexpected panel")
    files=[b+"_per_query.csv" for b in ("clap","msa","peav","caption")]
    base=[read(m/file) for file in files]
    new=[read(study/"followup/results"/file) for file in files]
    cf=base[0]
    names=["original","7b","lab","dense","glimmer","luna","terra","sol","astra"]
    labels=["Original post","Qwen2.5-7B","Qwen4-35B-A3B","Qwen3.8-27B","Muse Glimmer 1.5 30B",
            "GPT-6 Luna","GPT-6.1 Terra","GPT-6.2 Sol","GPT-6.3 Astra"]
    brief=["7B","Qwen4","27B","Glimmer","Luna","Terra","Sol","Astra"]
    local=names[1:5]
    for old,replay in zip(base,new,strict=True):
        require(set(old)==set(replay)==set(full), "Unmatched query IDs")
        for q in full:
            for model in ["original",*local,"lab_C","lab_D","lab_extract","lab_repair"]:
                require(abs(float(old[q][model])-float(replay[q][model]))<1e-12,
                        f"{q}/{model} replay mismatch")
            require(replay[q]["group"]==meta["levels"][q], f"{q} group changed")
            for model in names[1:]:
                require(bool(old[q][model+"_mask"])==(q in groups[2]), f"{q}/{model} mask coverage")
            if q not in groups[2]:
                require(replay[q]["lab_mask"] in ("nan",""), f"{q} unexpected masked score")
            else:
                require(abs(float(old[q]["lab_mask"])-float(replay[q]["lab_mask"]))<1e-12,
                        f"{q} mask mismatch")
            for model in names:
                require(bool(old[q][model])==(model not in ("sol","astra") or q in panel),
                        f"{q}/{model} unexpected coverage")

    def avg(d,model,qs=full):
        return mean(float(d[q][model]) for q in qs)

    rows=[]
    for key,label in zip(names,labels):
        if key in ("7b","luna"):
            rows.append([])
        row=[label]
        for sample,available in [(full,names[:7]),(panel,names)]:
            for d in base:
                if key not in available:
                    row.append("--")
                    continue
                value=avg(d,key,sample)
                best=max(avg(d,k,sample) for k in available)
                row.append(r"\textbf{"+fmt(value)+"}" if value==best else fmt(value))
        rows.append(row)
    out=table("ModelRows",rows)
    rows=[]
    for key,label in zip(names[1:],brief):
        row=[label]+[delta(avg(cf,key,g)-avg(cf,"original",g)) if all(cf[q][key] for q in g)
                     else "--" for g in groups]
        row.append(delta(avg(cf,key+"_mask",groups[2])-avg(cf,key,groups[2])))
        rows.append(row)
    out+=table("GroupRows",rows)
    variants=["original","lab_extract","lab_C","lab_D","lab"]
    tags=["Original","B. Selection","C. Paraphrase","D. Expansion","Standard"]
    best=[max(avg(d,k) for k in variants) for d in base]
    out+=table("AblationRows",[[label]+[
        r"\textbf{"+fmt(avg(d,k))+"}" if avg(d,k)==v else fmt(avg(d,k))
        for d,v in zip(base,best)] for k,label in zip(variants,tags)])
    # Compare E against C on exactly the same named requests, never on all 279.
    out+=table("KnowledgeRows", [
        [label]+[fmt(avg(d, key+"_"+variant, groups[2]))
                 for d in base[:2] for variant in ("C","E")]
        for key,label in (("lab","Qwen4"),("dense","27B"),("terra","Terra"))])
    for letter,key in zip("ABCDEZ",[*variants[:-1],"lab_E","lab"]):
        out+=r"\newcommand{\Jaws"+letter+"}{"+f"{float(cf['train_141'][key]):.3f}"+"}\n"
    out+=table("SingleRows",[[label]+[fmt(avg(d,k+"_single")) for d in new]
                             for k,label in zip(local,brief)])
    rows=[]
    rankers = root/"open_comparison/ablation/rankers.csv"
    fusion=read(rankers if rankers.exists() else root/"open_comparison/7b_lab_dense_glimmer/per_query.csv")
    require(set(fusion)==set(full), "Unmatched fusion IDs")
    for k,label in zip(local,brief):
        lost=[q for q in full if float(cf[q][k])<float(cf[q]["original"])]
        other=[sum(float(cf[q][j])>=float(cf[q]["original"]) for q in lost) if j!=k else "--" for j in local]
        rescued=sum(any(float(cf[q][j])>=float(cf[q]["original"]) for j in local) for q in lost)
        rows.append([label,len(lost),*other,rescued])
    out+=table("RecoveryRows",rows)
    rows=[]
    for k,label in zip(local+["joint","qwen_average","average"],
                       brief[:4]+["Joint features","Three Qwens","Four models"]):
        if k=="joint":
            rows.append([])
        diff=[float(fusion[q][k])-float(fusion[q]["7b"]) for q in full]
        rows.append([label,fmt(avg(fusion,k)),sum(v>0 for v in diff),sum(v==0 for v in diff),sum(v<0 for v in diff)])
    out+=table("FusionRows",rows)
    with (root/"open_comparison/ablation/omissions.csv").open() as f:
        omissions = list(csv.DictReader(f))
    require([x["omitted"] for x in omissions]==local, "Invalid ranker ablations")
    rows=[]
    for label, x in zip(brief, omissions):
        require(sum(int(x[v]) for v in ("win","tie","loss"))==len(full),
                "Wrong paired sample size")
        require(abs(float(x["mean"])+float(x["gain"])-avg(fusion,"average"))<1e-12,
                "Ablation gain inconsistent with full ensemble")
        rows.append([label,fmt(float(x["mean"])),fmt(float(x["gain"])),
                     x["win"],x["tie"],x["loss"],f'{float(x["holm_p"]):.3f}'.lstrip("0")])
    out+=table("OmissionRows",rows)
    output.write_text("% Generated by scripts/report_rows.py\n"+out)

if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("runs"))
    p.add_argument("--out",type=Path,default=Path("runs/report_rows.tex"))
    args=p.parse_args()
    main(args.root,args.out)
