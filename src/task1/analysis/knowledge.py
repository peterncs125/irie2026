"""Original-post annotations for research only. No qrels used for cohort selection."""
import json
import re

import pandas as pd

from src.task1.analysis.mechanisms import OUT, WORK, save, REPAIR

# Named reference whose sound is a target. Mask the name in both title and body.
ENTITIES = {
    4: "saw", 7: "Baltimora|Tarzan boy", 20: "Rainbow Six 3", 28: "Predator",
    37: "Chidori|Naruto", 39: "Calvin Harris", 49: "Vienna", 60: "Jurassic Park|Universal Studios",
    66: "Battelstar Galactica|Battlestar Galactica|all blacks|haka|new zealand",
    67: "Academy Awards", 68: "2001", 73: "Dead Space",
    77: "Blade Runner|Deckard|The Empire Strikes Back|Vader|Luke|Alien",
    84: "Disney|Blu[ -]Ray", 88: "Independence Day(: Resurgence)?", 91: "Kick-Ass",
    93: "Chidori|Naruto", 97: "the unit", 100: "metallica|st. Anger", 117: "simpsons|Homer",
    124: "London Underground", 138: "Howie|Wilhelm|Mortal Kombats?",
    141: "Jaws", 143: "Oscars?", 148: "Five Nights at Freddy's|fnaf", 155: "Kung pow",
    171: "Jumper", 174: "Face Off|starcraft", 186: "The Sweet|Blockbuster",
    192: "hunting unlimited 2008", 194: "My Bloody Valentine( 3-?D)?",
    198: "Gopher Broke", 214: "Pink Floyds?|One Of These Days",
    219: "fallout(ish)?|torment(ish)?|Planescape", 228: "Charles De Gaulle",
    235: "looney tunes", 237: "Mortal Kombat", 259: "Close Encounters Of The Third Kind",
}
# Reference-dependent requests without a named work. Available text may still have hints.
REFERENCE = {9, 29, 38, 42, 51, 59, 80, 103, 107, 109, 129, 133, 169, 193, 196, 210, 221, 266}
CONTEXT = {1, 3, 5, 6, 13, 15, 22, 24, 27, 32, 34, 35, 43, 46, 48, 50, 55, 64,
           71, 76, 82, 92, 99, 111, 114, 118, 123, 125, 126, 127, 140, 144, 157,
           159, 163, 164, 165, 166, 168, 172, 179, 182, 190, 191, 205, 208, 211, 212,
           215, 220, 229, 230, 233, 234, 236, 238, 240, 243, 250, 253, 256, 263, 269, 275, 279}


def main():
    manifest = json.loads((OUT / "manifest.json").read_text())
    prompts = manifest["prompts"]
    source = pd.read_csv(OUT / "types.csv").set_index("query_id").loc[list(prompts)]
    masked, levels = {}, {}
    for q, row in source.iterrows():
        i = int(q.split("_")[1])
        levels[q] = "K0"
        if i in ENTITIES:
            body, instructions = prompts[q].split("\n\nWrite a caption", 1)
            replaced, count = re.subn(ENTITIES[i], "[reference]", body, flags=re.I)
            if not count:
                raise ValueError(f"Missing entity in {q}")
            masked[q] = replaced + "\n\nWrite a caption" + instructions
            levels[q] = "K2"
        elif i in REFERENCE:
            levels[q] = "K3"
        elif i in CONTEXT:
            levels[q] = "K1"
    lengths = (source.title + " " + source["query"]).str.split().str.len()
    targets = [q for q in levels if levels[q] in ("K2", "K3")]
    controls = []
    for i, q in enumerate(sorted(targets, key=lengths.get, reverse=True)):
        group = "K0" if i % 2 == 0 else "K1"
        choices = [k for k, v in levels.items() if v == group and k not in controls]
        controls.append(min(choices, key=lambda k: abs(lengths[k] - lengths[q])))
    panel = targets + controls
    save(WORK / "groups.json", {"levels": levels, "panel": panel})
    save(WORK / "mask_prompts.json", masked)
    save(WORK / "extra_prompts.json", {q: prompts[q] for q in panel if q not in manifest["sample"]})
    # Blind repairs on all original 7B and Qwen4 outputs, including wins and ties.
    repairs = {}
    for model in ("lab", "7b"):
        raw = json.loads((OUT / f"{model}.json").read_text())
        for q, item in raw.items():
            row = source.loc[q]
            repairs[model + "_" + q] = REPAIR + json.dumps(
                {"title": row.title, "post": row["query"], "candidate": item["captions"]})
    save(WORK / "repair_prompts.json", repairs)
    print(pd.Series(levels).value_counts(), len(panel))


if __name__ == "__main__":
    main()
