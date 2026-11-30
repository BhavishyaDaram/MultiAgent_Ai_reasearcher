"""evaluate.py - benchmark every variant on a fixed question set.

    python evaluate.py --n 8 --max-urls 2                    # all variants, 8 questions
    python evaluate.py --variants baseline,critic --n 5      # only some variants
    python evaluate.py --report-only                         # rebuild tables from results.jsonl

Results are appended to results.jsonl after EVERY run, so if you hit a rate limit or
close the laptop you can re-run the same command and it resumes where it stopped.
"""
import argparse
import hashlib
import json
import os
import time

import pandas as pd

from agents import MODEL_NAME, judge_prompt, make_llm, parse_json_any, run_chain
from config import Flags, variant_name
from pipeline import run_research_pipeline

VARIANT_FLAGS = {
    "baseline": Flags(),
    "planner": Flags(planner=True),
    "critic": Flags(critic=True),
    "compact": Flags(compact=True),
    "schema": Flags(schema=True),
    "multi": Flags(multi=True),
    "planner+critic+compact+schema": Flags(planner=True, critic=True, compact=True, schema=True),
}
for _name, _flags in VARIANT_FLAGS.items():
    assert _name == variant_name(_flags), (_name, variant_name(_flags))

EXTRA_KEYS = ["n_notes", "n_pages", "n_subq", "replanned", "critic_rounds",
              "critic_change", "schema_retries", "schema_failed"]


def load_done(path: str) -> set:
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if r.get("ok"):  # failed runs are retried on resume
                        done.add((r["variant"], r["question"]))
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


def judge(question: str, state: dict, judge_llm) -> dict:
    evidence = "\n".join(f"- {n['claim']} ({n['url']})" for n in state["notes"])[:6000]
    raw = run_chain(judge_prompt, {"question": question, "evidence": evidence or "(none)",
                                   "report": state["report"][:8000]},
                    None, "judge", model=judge_llm)
    obj = parse_json_any(raw)
    if not isinstance(obj, dict):
        raise ValueError(f"judge returned unparsable output: {raw[:120]}")
    clamp = lambda v: max(1, min(5, int(v)))
    return {"correctness": clamp(obj["correctness"]), "citations": clamp(obj["citations"]),
            "judge_reason": str(obj.get("reason", ""))[:300]}


def run_one(name: str, flags: Flags, question: str, judge_llm) -> dict:
    rec = {"variant": name, "question": question, "ok": False, "error": ""}
    try:
        state = run_research_pipeline(question, flags=flags)
        rec.update(state["metrics"])
        rec.update(judge(question, state, judge_llm))
        rec["ok"] = True
        folder = os.path.join("eval_runs", name.replace("+", "_"))
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, hashlib.md5(question.encode()).hexdigest()[:10] + ".md"), "w",
                  encoding="utf-8") as f:
            f.write(f"# {question}\n\n{state['report']}\n")
    except Exception as e:  # one bad run must not stop a 50-run benchmark
        rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return rec


def md_table(df: pd.DataFrame) -> str:
    def fmt(v):
        if isinstance(v, float):
            return "-" if pd.isna(v) else f"{v:,.2f}"
        return str(v)
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(v) for v in row) + " |")
    return "\n".join(lines)


def summarize(path: str, out_prefix: str = "results"):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    df = pd.DataFrame(rows)
    if df.empty:
        print("No results yet.")
        return
    df = df.drop_duplicates(["variant", "question"], keep="last")  # latest attempt wins
    for k in EXTRA_KEYS:
        if k not in df.columns:
            df[k] = float("nan")
    order = [v for v in VARIANT_FLAGS if v in set(df["variant"])]
    main, behaviour = [], []
    base_tokens = None
    for v in order:
        sub = df[df["variant"] == v]
        ok = sub[sub["ok"] == True]  # noqa: E712
        if ok.empty:
            main.append({"Variant": v, "Runs ok": f"0/{len(sub)}"})
            continue
        tokens = ok["tokens_total"].mean()
        if v == "baseline":
            base_tokens = tokens
        main.append({
            "Variant": v, "Runs ok": f"{len(ok)}/{len(sub)}",
            "Correctness (1-5)": ok["correctness"].mean(),
            "Citations (1-5)": ok["citations"].mean(),
            "Tokens/run": tokens,
            "Peak prompt (tokens)": ok["peak_in"].mean(),
            "Steps/run": ok["steps"].mean(),
            "Seconds/run": ok["seconds"].mean(),
            "Est. cost $/run": ok["cost_usd"].mean(),
            "Tokens vs baseline": (f"{(tokens / base_tokens - 1) * 100:+.0f}%"
                                   if base_tokens else "-"),
        })
        behaviour.append({
            "Variant": v,
            "Avg notes": ok["n_notes"].mean(),
            "Avg pages read": ok["n_pages"].mean(),
            "Critic revised answer (% runs)": (ok["critic_rounds"] > 0).mean() * 100
            if ok["critic_rounds"].notna().any() else float("nan"),
            "Avg text changed by critic (%)": ok["critic_change"].mean() * 100,
            "Re-plan changed plan (% runs)": ok["replanned"].mean() * 100,
            "Avg schema retries": ok["schema_retries"].mean(),
            "Schema fallback (% runs)": ok["schema_failed"].fillna(0).mean() * 100
            if ok["schema_retries"].notna().any() else float("nan"),
        })
    t1, t2 = pd.DataFrame(main), pd.DataFrame(behaviour)
    text = ("## Results\n\n" + md_table(t1) + "\n\n## Behaviour of each component\n\n"
            + md_table(t2) + f"\n\nModel: `{MODEL_NAME}`. Token cost is estimated from the "
            "price constants in config.py.\n")
    print("\n" + text)
    t1.to_csv(f"{out_prefix}.csv", index=False)
    with open(f"{out_prefix}.md", "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Saved {out_prefix}.csv and {out_prefix}.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="eval/questions.json")
    ap.add_argument("--n", type=int, default=8, help="questions per variant")
    ap.add_argument("--variants", default=",".join(VARIANT_FLAGS))
    ap.add_argument("--max-urls", type=int, default=2, help="pages read per search")
    ap.add_argument("--out", default="results.jsonl")
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds between runs")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()

    if not a.report_only:
        with open(a.questions, encoding="utf-8") as f:
            questions = json.load(f)[:a.n]
        names = [v.strip() for v in a.variants.split(",") if v.strip()]
        unknown = [v for v in names if v not in VARIANT_FLAGS]
        if unknown:
            raise SystemExit(f"Unknown variants {unknown}. Choose from {list(VARIANT_FLAGS)}")
        judge_llm = make_llm(os.getenv("JUDGE_MODEL", MODEL_NAME))
        done = load_done(a.out)
        total = len(names) * len(questions)
        count = 0
        for name in names:
            flags = Flags(**{**VARIANT_FLAGS[name].__dict__, "max_urls": a.max_urls})
            for q in questions:
                count += 1
                if (name, q) in done:
                    print(f"[{count}/{total}] skip (already done): {name} | {q[:50]}")
                    continue
                print(f"[{count}/{total}] {name} | {q[:60]}")
                rec = run_one(name, flags, q, judge_llm)
                with open(a.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print("   ->", "ok" if rec["ok"] else f"FAILED {rec['error']}")
                if a.sleep:
                    time.sleep(a.sleep)
    summarize(a.out)


if __name__ == "__main__":
    main()
