"""RQ2 (exploratory): does a weight-free adaptation (workspace notes) change accuracy and cost of Qwen3.5-9B?
Run inside the audit folder (needs audit.py, data/context, out/tasks.jsonl).  python rq2_notes.py [--budget 4]
"""
import argparse, json, random, re, statistics as st
from concurrent.futures import ThreadPoolExecutor
import audit
from scorer import question_scorer

MODEL, RUNS, MAX_TURNS, TEMP = "qwen/qwen3.5-9b", 3, 10, 0.7
# tasks whose gold answer was reviewed as correct
OK = "t002 t003 t005 t009 t011 t012 t013 t017 t023 t025 t027 t028 t029 t031 t032 t037 t038".split()
OUT = audit.ROOT / "rq2"
spent = [0.0]

def call(c, model, msgs, budget, **kw):
    prior = spent[0]
    if prior >= budget: raise RuntimeError("budget cap reached")
    extra = {"usage": {"include": True}, "reasoning": {"enabled": False}}
    for attempt in range(6):
        audit.throttle(model)
        try:
            r = c.chat.completions.create(model=model, messages=msgs, max_tokens=4000, extra_body=extra, **kw)
            if r.choices: break
            raise RuntimeError("empty response")
        except Exception as e:
            if attempt == 5 or getattr(e, "status_code", 500) not in (429, 500, 502, 503, 529): raise
            audit.time.sleep(15 * (attempt + 1))
    u = r.usage.model_dump()
    with audit.lock: spent[0] += u.get("cost") or 0
    return r.choices[0].message.content or "", u

def notes(c, budget):
    """Written by the author model from the manual and column names only; it never sees the tasks."""
    p = OUT / "notes.md"
    if not p.exists():
        head = open(audit.CTX / "payments.csv").readline()
        text, _ = call(c, audit.AUTHOR, [{"role": "user", "content":
            "Write concise working notes (under 500 words) for an analyst who will answer questions on this data. "
            "Cover the fee formula, how fee-rule conditions match, and pitfalls.\n\n"
            f"payments.csv columns: {head}\n\nmanual.md:\n{(audit.CTX / 'manual.md').read_text()}"}], budget)
        p.write_text(text)
    return p.read_text()

def episode(c, task, note, budget):
    files = ", ".join(sorted(f.name for f in audit.CTX.iterdir() if not f.name.startswith(".")))
    msgs = [{"role": "user", "content":
        f"You answer a question using files in the current directory: {files}.\n"
        + (f"\nWorkspace notes:\n{note}\n" if note else "")
        + f"\nTo run code, reply with one ```python block (print what you need; each block runs in a fresh process; "
          f"allowed imports: {', '.join(sorted(audit.ALLOWED))}). When done, reply with a line 'FINAL: <answer>'.\n\n"
          f"Question: {task['question']}\nFormat: {task['guidelines']}"}]
    tokens = out_tokens = 0
    answer, turns = "", 0
    for turns in range(1, MAX_TURNS + 1):
        text, u = call(c, MODEL, msgs, budget, temperature=TEMP)
        tokens += u.get("prompt_tokens") or 0; out_tokens += u.get("completion_tokens") or 0
        msgs.append({"role": "assistant", "content": text})
        code = re.search(r"```python\n(.*?)```", text, re.S)
        if code:
            try: obs = audit.run_code(code.group(1), timeout=120)[:4000]
            except Exception as e: obs = f"ERROR: {str(e)[-1200:]}"
            msgs.append({"role": "user", "content": f"Output:\n{obs}"}); continue
        final = re.search(r"FINAL:\s*(.+)", text, re.S)
        if final: answer = final.group(1).strip(); break
        msgs.append({"role": "user", "content": "Reply with a python block or a FINAL: line."})
    return {"reward_score": float(bool(answer) and question_scorer(answer, task["gold"])), "turns": turns,
            "api_usage": {"prompt_tokens": tokens, "completion_tokens": out_tokens}, "answer": answer, "messages": msgs}

def summary():
    data = {}
    for cond in ("base", "notes"):
        for f in (OUT / cond / "results").glob("*.json"):
            r = json.loads(f.read_text()); data.setdefault(cond, {}).setdefault(f.stem.split("_")[0], []).append(r)
    ids = sorted(set(data.get("base", {})) & set(data.get("notes", {})))
    if not ids: return print("no paired results yet")
    rng = random.Random(0)
    print(f"{len(ids)} questions, {sum(len(data[c][i]) for c in data for i in ids)} episodes")
    for name, get, scale in (("accuracy %", lambda r: r["reward_score"], 100), ("turns", lambda r: r["turns"], 1),
                             ("prompt tokens", lambda r: r["api_usage"]["prompt_tokens"], 1)):
        m = {c: [st.mean(map(get, data[c][i])) * scale for i in ids] for c in ("base", "notes")}
        d = [b - a for a, b in zip(m["base"], m["notes"])]
        boot = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(10000))
        print(f"{name:14s} base {st.mean(m['base']):9.1f}  notes {st.mean(m['notes']):9.1f}  "
              f"diff {st.mean(d):+9.1f}  95% CI [{boot[250]:.1f}, {boot[9749]:.1f}]")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--budget", type=float, default=4.0); a = ap.parse_args()
    tasks = {t["id"]: t for t in audit.read("tasks.jsonl")}
    for cond in ("base", "notes"): (OUT / cond / "results").mkdir(parents=True, exist_ok=True)
    c = audit.client(); note = notes(c, a.budget)
    jobs = [(i, k, cond) for i in OK for k in range(RUNS) for cond in ("base", "notes")
            if not (OUT / cond / "results" / f"{i}_{k}.json").exists()]
    def one(j):
        i, k, cond = j
        try:
            r = episode(c, tasks[i], note if cond == "notes" else "", a.budget)
            (OUT / cond / "results" / f"{i}_{k}.json").write_text(json.dumps(r))
            print(i, k, cond, "correct" if r["reward_score"] else "wrong", f"turns={r['turns']} (spent ${spent[0]:.2f})")
        except Exception as e: print(i, k, cond, "failed:", str(e)[:150])
    with ThreadPoolExecutor(4) as ex: list(ex.map(one, jobs))
    summary()
