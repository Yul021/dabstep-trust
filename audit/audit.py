"""RQ3 audit: how often is an execution-derived gold answer wrong?
Simplified, standalone task generator and auditor, written for this course project.

  python audit.py generate --n 5     # author writes question + code; code output = gold
  python audit.py answer             # a different-family auditor answers each task 3 times
  python audit.py sheet              # build review.csv for manual labelling
  python audit.py stats              # error rate + Wilson 95% interval from your labels
"""
import argparse, ast, collections, csv, json, os, random, re, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from scorer import question_scorer

ROOT = Path(__file__).resolve().parent
CTX = ROOT / "data" / "context"
OUT = ROOT / "out"; OUT.mkdir(exist_ok=True)
AUTHOR = os.getenv("AUTHOR_MODEL", "qwen/qwen3.8-27b")
AUDITOR = os.getenv("AUDITOR_MODEL", "anthropic/claude-sonnet-5")
SEED = 20261215
FAMILIES = {
 "fee_amount": "total fees a merchant pays for a given day or month, using fees.json matching rules",
 "applicable_fee_ids": "which fee rule IDs apply to a merchant in a given period",
 "counterfactual_rate": "change in fees if the rate of one fee rule were different",
 "cheapest_scheme": "which card scheme or ACI gives the lowest or highest fees for a hypothetical transaction value",
 "average_fee": "average fee for a card scheme / account type / MCC at a given amount",
 "fraud_rate": "fraud rate by a segment, following the manual's definition",
 "aggregate_payments": "filtered aggregation or top-k over payments.csv",
 "merchant_join": "a question that joins payments with merchant_data.json or merchant_category_codes.csv",
}
ALLOWED = {"pandas", "numpy", "json", "re", "math", "datetime", "collections", "itertools", "statistics",
           "csv", "random", "hashlib", "decimal", "typing", "functools", "operator"}
BANNED = {"open_code", "eval", "exec", "compile", "__import__", "input", "breakpoint", "globals", "getattr", "setattr"}
lock = threading.Lock()
spent = [0.0]
BUDGET = 25.0
next_slot = collections.defaultdict(float)

def throttle(model):  # new OpenRouter accounts: 20 requests/min per model
    with lock:
        t = max(time.time(), next_slot[model]); next_slot[model] = t + 3.6
    time.sleep(max(0, t - time.time()))

def client():
    from openai import OpenAI
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"], max_retries=0, timeout=300)

def chat(c, model, messages):
    if spent[0] >= BUDGET:
        raise RuntimeError("budget cap reached")
    extra = {"usage": {"include": True}}
    if model.startswith("qwen/"):
        extra["reasoning"] = {"enabled": False}
    for attempt in range(6):
        throttle(model)
        try:
            r = c.chat.completions.create(model=model, messages=messages, max_tokens=8000, extra_body=extra); break
        except Exception as e:
            if attempt == 5 or getattr(e, "status_code", 500) not in (429, 500, 502, 503, 529): raise
            print(f"  API error {getattr(e, 'status_code', '?')}, waiting..."); time.sleep(20 * (attempt + 1))
    cost = (r.usage.model_dump().get("cost") or 0) if r.usage else 0
    with lock:
        spent[0] += cost
        with open(OUT / "cost.log", "a") as f: f.write(f"{model}\t{cost}\n")
    return r.choices[0].message.content or ""

def check_code(code):
    """Basic guard for model-written code. This is NOT a real sandbox."""
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            bad = [n for n in names if n.split(".")[0] not in ALLOWED]
            if bad: raise ValueError(f"import not allowed: {bad}")
        if isinstance(node, ast.Name) and node.id in BANNED: raise ValueError(f"not allowed: {node.id}")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("__") or node.attr in {"system", "popen", "read_pickle", "to_pickle"}):
            raise ValueError(f"not allowed: {node.attr}")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and re.match(r"(https?:|/|~)|.*\.\./", node.value):
            if len(node.value) > 1: raise ValueError("paths outside the data folder / URLs not allowed")

def run_code(code, timeout=180):
    check_code(code)
    env = {"PATH": os.environ.get("PATH", "")}  # the API key is not passed to model code
    p = subprocess.run([sys.executable, "-c", code], cwd=CTX, env=env, capture_output=True, text=True, timeout=timeout)
    if p.returncode: raise RuntimeError(p.stderr[-1500:])
    return p.stdout.strip()

def context():
    head = lambda f, n=6: "".join(open(CTX / f).readlines()[:n])
    return (f"Files in the current directory:\n- payments.csv:\n{head('payments.csv')}\n"
            f"- merchant_data.json:\n{(CTX/'merchant_data.json').read_text()[:1500]}\n"
            f"- fees.json (first part):\n{(CTX/'fees.json').read_text()[:1500]}\n"
            f"- acquirer_countries.csv:\n{head('acquirer_countries.csv')}\n"
            f"- merchant_category_codes.csv:\n{head('merchant_category_codes.csv')}\n"
            f"- payments-readme.md:\n{(CTX/'payments-readme.md').read_text()}\n"
            f"- manual.md:\n{(CTX/'manual.md').read_text()}")

def read(name):
    p = OUT / name
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []

def append(name, row):
    with lock:
        with open(OUT / name, "a") as f: f.write(json.dumps(row) + "\n")

def shingles(s):
    w = re.findall(r"\w+", s.lower()); return {tuple(w[i:i+8]) for i in range(len(w) - 7)}

def official_shingles():
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("adyen/DABstep", "data/tasks/all.jsonl", repo_type="dataset")
    return set().union(*(shingles(json.loads(l)["question"]) for l in open(p)))  # used only to reject copies

def parse(out):
    code = re.search(r"```(?:python|py)\s*\n(.*?)```", out, re.S)
    meta = None
    for m in re.finditer(r"\{", out):
        try: obj = json.JSONDecoder(strict=False).raw_decode(out[m.start():])[0]
        except ValueError: continue
        if isinstance(obj, dict) and {"question", "guidelines"} <= obj.keys(): meta = obj
    if not code or not meta: raise ValueError("unparseable reply: missing " + ("code" if not code else "question JSON"))
    return {"code": code.group(1), "question": str(meta["question"]), "guidelines": str(meta["guidelines"])}

def generate(n):
    c, ctx, off, rng = client(), context(), official_shingles(), random.Random(SEED)
    have, attempts, fams = len(read("tasks.jsonl")), len(read("rejected.jsonl")), list(FAMILIES)
    seen = {t["question"] for t in read("tasks.jsonl")}
    while have < n and attempts < n * 4:
        fam = fams[(have + attempts) % len(fams)]
        hint = f"merchant index {rng.randrange(5)}, month {rng.randrange(1,13)}, draw {rng.randrange(10**6)}"
        prompt = (f"{ctx}\n\nWrite ONE new multi-step question of family '{fam}': {FAMILIES[fam]}.\n"
                  f"Vary the parameters using this hint: {hint}. Use only entities that exist in the data. "
                  f"Import only from: {', '.join(sorted(ALLOWED))}. No randomness in the code.\n"
                  "First write the solution as Python (pandas allowed) that reads the files by relative name and prints ONLY the final answer. "
                  "Then write the question to ask for exactly what the code computes, and an answer-format guideline.\n"
                  'Reply with:\n```python\n<code>\n```\n```json\n{"question": "...", "guidelines": "..."}\n```')
        row = {"family": fam}
        try:
            out = chat(c, AUTHOR, [{"role": "user", "content": prompt}])
            row.update(parse(out))
            gold = run_code(row["code"])
            if not gold or gold.lower() in {"nan", "none", "[]"} or len(gold) > 600: raise ValueError("empty or oversized answer")
            if run_code(row["code"]) != gold: raise ValueError("replay mismatch")
            if question_scorer("0.000123 zzz", gold): raise ValueError("scorer accepts a wrong answer")
            if shingles(row["question"]) & off: raise ValueError("overlaps an official question")
            if row["question"] in seen: raise ValueError("duplicate")
            seen.add(row["question"]); append("tasks.jsonl", {"id": f"t{have:03d}", "gold": gold, **row}); have += 1
            print(f"[{have}/{n}] {fam}: {gold[:60]}  (spent ${spent[0]:.2f})")
        except Exception as e:
            attempts += 1; append("rejected.jsonl", {**row, "reason": str(e)[:300]}); print("rejected:", str(e)[:120])
            if "budget" in str(e): break

def solve(c, task, ctx):
    msgs = [{"role": "user", "content": f"{ctx}\n\nSolve the question. To run code, reply with one ```python block (pandas allowed, print what you need; "
             "each block runs in a fresh process). When done, reply with a line 'FINAL: <answer>'. If the question is ambiguous, "
             f"still give your best answer.\n\nQuestion: {task['question']}\nFormat: {task['guidelines']}"}]
    for _ in range(10):
        out = chat(c, AUDITOR, msgs); msgs.append({"role": "assistant", "content": out})
        code = re.search(r"```python\n(.*?)```", out, re.S)
        if code:
            try: obs = run_code(code.group(1))[:4000]
            except Exception as e: obs = f"ERROR: {str(e)[-1200:]}"
            msgs.append({"role": "user", "content": f"Output:\n{obs}"}); continue
        final = re.search(r"FINAL:\s*(.+)", out, re.S)
        if final: return final.group(1).strip(), msgs[1:]
        msgs.append({"role": "user", "content": "Reply with a python block or a FINAL: line."})
    return "", msgs[1:]

def answer():
    c, ctx = client(), context()
    done = {(a["id"], a["run"]) for a in read("answers.jsonl")}
    jobs = [(t, r) for t in read("tasks.jsonl") for r in range(3) if (t["id"], r) not in done]
    def one(job):
        t, r = job
        try:
            ans, trace = solve(c, t, ctx)
            append("answers.jsonl", {"id": t["id"], "run": r, "answer": ans, "agree": bool(ans) and question_scorer(ans, t["gold"]), "trace": trace})
            print(t["id"], r, "agree" if question_scorer(ans or "?", t["gold"]) else "DISAGREE", f"(spent ${spent[0]:.2f})")
        except Exception as e: print(t["id"], r, "failed:", str(e)[:150])
    with ThreadPoolExecutor(2) as ex: list(ex.map(one, jobs))

def sheet():
    by = collections.defaultdict(list)
    for a in read("answers.jsonl"): by[a["id"]].append(a)
    tasks = [t for t in read("tasks.jsonl") if len(by[t["id"]]) == 3]
    flagged = [t for t in tasks if not any(a["agree"] for a in by[t["id"]])]
    rest = [t for t in tasks if t not in flagged]
    check = random.Random(SEED).sample(rest, min(10, len(rest)))
    if (OUT / "review.csv").exists(): sys.exit("out/review.csv exists; rename it first so labels are not overwritten")
    with open(OUT / "review.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "group", "family", "question", "guidelines", "gold", "auditor_1", "auditor_2", "auditor_3", "code", "label", "note"])
        for g, ts in (("flagged", flagged), ("agreed_check", check)):
            for t in ts:
                w.writerow([t["id"], g, t["family"], t["question"], t["guidelines"], t["gold"], *[a["answer"] for a in by[t["id"]]], t["code"], "", ""])
    print(f"{len(tasks)} tasks, {len(flagged)} flagged, {len(check)} agreed to spot-check -> out/review.csv")
    print("label each row: ok | gold_wrong | ambiguous | multiple_valid | format")

def wilson(k, n, z=1.96):
    if not n: return (0, 0)
    p = k / n; d = 1 + z*z/n; mid = p + z*z/(2*n); h = z * ((p*(1-p)/n + z*z/(4*n*n)) ** .5)
    return ((mid - h) / d, (mid + h) / d)

def stats():
    by = collections.defaultdict(list)
    for a in read("answers.jsonl"): by[a["id"]].append(a)
    n = sum(len(v) == 3 for v in by.values())
    rows = list(csv.DictReader(open(OUT / "review.csv")))
    if any(r["label"].strip() not in {"ok", "gold_wrong", "ambiguous", "multiple_valid", "format"} for r in rows): sys.exit("some rows are unlabelled or misspelled")
    bad = [r for r in rows if r["label"].strip() != "ok"]
    for name, k in (("any defect", len(bad)), ("gold wrong", sum(r["label"].strip() == "gold_wrong" for r in bad))):
        lo, hi = wilson(k, n); print(f"{name}: {k}/{n} = {k/n:.1%}  Wilson 95% [{lo:.1%}, {hi:.1%}]  (found by review)")
    chk = [r for r in rows if r["group"] == "agreed_check"]
    k = sum(r["label"].strip() != "ok" for r in chk); lo, hi = wilson(k, len(chk))
    print(f"miss rate among agreed tasks: {k}/{len(chk)} [{lo:.1%}, {hi:.1%}]")
    print("by label:", dict(collections.Counter(r["label"] for r in bad)))
    print("by family:", dict(collections.Counter(r["family"] for r in bad)))
    print("rejected at generation:", dict(collections.Counter(r["reason"].split(":")[0][:40] for r in read("rejected.jsonl"))))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["generate", "answer", "sheet", "stats"]); ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--budget", type=float, default=25.0); a = ap.parse_args(); BUDGET = a.budget
    prior = OUT / "cost.log"
    if prior.exists(): spent[0] = sum(float(l.split("\t")[1]) for l in prior.read_text().splitlines())
    {"generate": lambda: generate(a.n), "answer": answer, "sheet": sheet, "stats": stats}[a.cmd]()
