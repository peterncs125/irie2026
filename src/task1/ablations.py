"""Group ablations of the final Task 1 method: what each mechanism and expert contributes.

    uv run python -m src.task1.ablations                       # configs/audio_final.yaml

Each variant removes or replaces a whole group of scores from the final config, is run and
logged like any experiment, and is compared with the full method by a paired test on the
same train queries (src/significance.py). Groups, not single scores, are removed because
the scores overlap: dropping one rarely matters, while dropping a group can.
"""
import argparse
import copy

import pandas as pd
import yaml

from src.run import run_experiment
from src.significance import paired_test

AUDIO_MODELS = {"clap_fusion_w10": "CLAP", "clap_msa_w10": "CLAP music/speech", "peav_large_w30": "PE-AV"}


def variants(cfg):
    """{name: (mechanism, description, config)} for every ablation of `cfg`."""
    feats = cfg["features"]

    def keep(pred, **overrides):
        c = copy.deepcopy(cfg)
        c["features"] = [f for f in feats if pred(f)]
        for key, value in overrides.items():
            c.setdefault(key, {}).update(value)
        return c

    # Mechanism 1 removed: every expert reads only the original post.
    no_rw = copy.deepcopy(cfg)
    no_rw["features"] = []
    for f in feats:
        g = f.replace("audio_rewrite_post@", "audio_post@").replace("audio_rewrite@", "audio_post@")
        if not f.startswith("caption_rewrite:") and g not in no_rw["features"]:
            no_rw["features"].append(g)
    no_rw.setdefault("adapter", {})["text_mode"] = "title_query"

    out = {
        "full": ("", "final method", copy.deepcopy(cfg)),
        "no_rewrite": ("1 read the request", "post only, no LLM rewrite", no_rw),
        "only_clap": ("2 several experts", "one expert: CLAP only",
                      keep(lambda f: f.endswith("@clap_fusion_w10") or "@" not in f and ":" not in f)),
        "without_captions": ("2 several experts", "no caption matching", keep(lambda f: not f.startswith("caption_"))),
    }
    for tag, label in AUDIO_MODELS.items():
        out[f"without_{tag}"] = ("2 several experts", f"without {label}", keep(lambda f, t=tag: not f.endswith(f"@{t}")))
    out["without_adapters"] = ("3 learn from labels", "no adapters", keep(lambda f: not f.startswith("adapter@")))
    out["without_reference"] = ("3 learn from labels", "no reference audio", keep(lambda f: f != "reference"))
    out["without_label_scores"] = ("3 learn from labels", "no adapters, no reference audio",
                                   keep(lambda f: not f.startswith("adapter@") and f != "reference"))
    for name, (_, _, c) in out.items():
        c["name"] = f"ablation_{name}"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/audio_final.yaml")
    cfg = yaml.safe_load(open(ap.parse_args().config))

    runs = {name: (mech, desc, run_experiment(c)) for name, (mech, desc, c) in variants(cfg).items()}
    score = {name: pd.read_csv(r / "per_query.csv").set_index("query_id").score for name, (_, _, r) in runs.items()}
    rows = []
    for name, (mech, desc, _) in runs.items():
        a, b = score["full"].align(score[name], join="inner")
        diff, lo, hi, p = paired_test(a.to_numpy(), b.to_numpy())
        rows.append({"mechanism": mech, "variant": desc, "nDCG@10": round(b.mean(), 3),
                     "vs full": round(diff, 3), "95% CI": f"[{lo:+.3f}, {hi:+.3f}]", "p": round(p, 4)})
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
