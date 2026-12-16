"""Dataset statistics. Usage: python dataset_stats.py [path/to/data/context]"""
import collections, json, re, sys
from pathlib import Path
here = Path(__file__).resolve().parent
rd = lambda p: [json.loads(l) for l in open(p)]
off = rd(here / "official450.jsonl")
gen = rd(here.parent / "audit/out/tasks.jsonl")
q = [o["extra_info"]["question"] for o in off]
print("official:", len(off), dict(collections.Counter(o["level"] for o in off)))
words = lambda s: re.findall(r"[a-z0-9_]+", s.lower())
def grams(s): w = words(s); return {tuple(w[i:i+2]) for i in range(len(w) - 1)}
def med(x): x = sorted(x); return (x[(len(x)-1)//2] + x[len(x)//2]) / 2
print("median question words: official %.0f, generated %.0f" % (med([len(words(s)) for s in q]), med([len(words(t["question"])) for t in gen])))
def kind(g):
    g = g.strip()
    if re.fullmatch(r"-?\d+(\.\d+)?%?", g): return "number"
    if g.startswith("["): return "list"
    return "text"
print("generated answer types:", dict(collections.Counter(kind(t["gold"]) for t in gen)))
print("generated per family:", dict(collections.Counter(t["family"] for t in gen)))
G = [grams(s) for s in q]
sim = [max(len(grams(t["question"]) & g) / len(grams(t["question"]) | g) for g in G) for t in gen]
print("nearest official question, bigram Jaccard: min %.2f median %.2f max %.2f" % (min(sim), med(sim), max(sim)))
h = collections.Counter(min(int(s * 10), 9) for s in sim)
print("histogram:", {f"{i/10:.1f}-{(i+1)/10:.1f}": h[i] for i in range(max(h) + 1)})
if len(sys.argv) > 1:
    import csv
    c = Path(sys.argv[1])
    p = list(csv.DictReader(open(c / "payments.csv")))
    print("payments:", len(p), "merchants:", len(json.load(open(c / "merchant_data.json"))), "fee rules:", len(json.load(open(c / "fees.json"))))
    print("card schemes:", sorted({r["card_scheme"] for r in p}))
