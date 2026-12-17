"""Flagging rules for the RQ3 audit, scored on the reviewed tasks. Usage: python ablation.py"""
import collections, csv, itertools, json
from pathlib import Path

out = Path(__file__).resolve().parent.parent / "audit" / "out"
label = {r["id"]: r["label"].strip() for r in csv.DictReader(open(out / "review.csv", encoding="utf-8"))}
runs = collections.defaultdict(dict)
for line in open(out / "answers.jsonl", encoding="utf-8"):
    a = json.loads(line)
    runs[a["id"]][a["run"]] = a
bad = {i for i in label if label[i] != "ok"}

def evaluate(name, rule, subsets):
    res = []
    for s in subsets:
        flagged = {i for i in label if rule([runs[i][r] for r in s])}
        res.append((len(flagged), len(flagged & bad)))
    n, hit = (sum(c) / len(res) for c in zip(*res))
    print(f"{name:32s} flagged {n:5.1f}  precision {hit/n:4.0%}  recall {hit/len(bad):4.0%}")

all_disagree = lambda a: not any(x["agree"] for x in a)
majority = lambda a: 2 * sum(not x["agree"] for x in a) > len(a)
nonempty = lambda a: any(x["answer"] for x in a) and all_disagree([x for x in a if x["answer"]])

print(f"{len(label)} reviewed tasks, {len(bad)} defects")
evaluate("1 run (mean of 3)", all_disagree, [(0,), (1,), (2,)])
evaluate("2 runs, all disagree (mean)", all_disagree, list(itertools.combinations(range(3), 2)))
evaluate("3 runs, all disagree", all_disagree, [(0, 1, 2)])
evaluate("3 runs, majority disagree", majority, [(0, 1, 2)])
evaluate("3 runs, non-empty answers only", nonempty, [(0, 1, 2)])
