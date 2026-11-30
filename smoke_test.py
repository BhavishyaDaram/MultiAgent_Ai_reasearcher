
import json
import os
import re
import sys
import tempfile
from types import SimpleNamespace

os.environ.setdefault("GOOGLE_API_KEY", "fake")
os.environ.setdefault("TAVILY_API_KEY", "fake")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import agents  # noqa: E402
import evaluate  # noqa: E402
import pipeline  # noqa: E402
from config import Flags  # noqa: E402


def fake_invoke(model, messages):
    c = messages[-1].content
    if "Break this question into 3 sub-questions" in c:
        text = '["history of the topic", "main risks of the topic", "future outlook of the topic"]'
    elif "Decide whether the remaining sub-questions" in c:
        text = '{"changed": true, "sub_questions": ["revised risks sub-question"]}'
    elif "Read the page and return ONLY a JSON object" in c:
        url = re.search(r"Source URL: (\S+)", c).group(1)
        text = json.dumps({"summary": f"Short summary of {url}.",
                           "claims": [f"Claim {i} from {url} with concrete detail 20{i}0." for i in range(3)]})
    elif "Check every factual claim in the report" in c:
        revised = "REVISED" in c.split("Evidence notes")[0]
        text = ('{"unsupported_claims": [], "contradictions": []}' if revised else
                '{"unsupported_claims": ["claim that needs evidence"], "contradictions": ["note 1 vs note 2"]}')
    elif "Validation error from your last attempt" in c:
        err = re.search(r"last attempt \(otherwise None\):\n(.*?)\n\nReturn ONLY", c, re.S).group(1).strip()
        urls = re.findall(r"\(source: (\S+?)\)", c) or ["https://x.example"]
        revising = "otherwise None):\nNone\n\nIssues" not in c
        if err == "None" and not revising:   # first attempt is deliberately invalid
            claims = [{"text": "A claim with a made up source", "confidence": "high",
                       "source_urls": ["https://not-in-notes.example"]}] * 3
        else:
            claims = [{"text": f"Valid claim number {i} about the topic.", "confidence": "medium",
                       "source_urls": [urls[i % len(urls)]]} for i in range(3)]
        summary = "word " * 90 + ("REVISED" if revising else "")
        text = json.dumps({"summary": summary, "claims": claims})
    elif "Write a detailed research report" in c:
        revised = "otherwise None):\nNone\n\nIssues" not in c
        text = "# Report\nIntroduction [1]. Key findings [2][3]. " + ("REVISED " if revised else "") + "x" * 400
    elif "Review the research report below" in c:
        text = "Score: 8/10\nStrengths:\n- ok\nAreas to Improve:\n- ok\nOne line verdict:\nfine"
    elif "Score the answer on two criteria" in c:
        text = '{"correctness": 4, "citations": 3, "reason": "fake judge"}'
    else:
        raise AssertionError("unrecognised prompt: " + c[:80])
    return SimpleNamespace(content=text, usage_metadata={
        "input_tokens": len(c) // 4, "output_tokens": len(text) // 4})


class FakeTool:
    def __init__(self, fn):
        self.fn = fn

    def invoke(self, arg):
        return self.fn(arg if isinstance(arg, str) else list(arg.values())[0])


def fake_search(q):
    tag = abs(sum(map(ord, q))) % 97
    urls = ["https://shared.example/common", f"https://site{tag}.example/a",
            f"https://site{tag}.example/b", f"https://bad.example/{tag}"]
    return "\n---\n".join(f"Title: T{i}\nURL: {u}\nSnippet: s\n" for i, u in enumerate(urls))


def fake_scrape(url):
    return "Could not scrape URL: boom" if "bad.example" in url else (f"Page text for {url}. " * 40)


agents.invoke_llm = fake_invoke
pipeline.web_search = FakeTool(fake_search)
pipeline.scrape_url = FakeTool(fake_scrape)


def run(**kw):
    return pipeline.run_research_pipeline("test topic", flags=Flags(**kw))


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        raise SystemExit(1)


def main():
    tmp = tempfile.mkdtemp()
    os.chdir(tmp)
    import contextlib
    import io
    quiet = contextlib.redirect_stdout(io.StringIO())

    with quiet:
        base = run()
        planner = run(planner=True)
        critic = run(critic=True)
        compact = run(compact=True)
        schema = run(schema=True)
        multi = run(multi=True)
        combo = run(planner=True, critic=True, compact=True, schema=True)

    print("baseline")
    for k in ("search_results", "scraped_content", "report", "feedback", "metrics"):
        check(k in base, f"state has '{k}' (app.py compatible)")
    check(base["metrics"]["tokens_total"] > 0 and base["metrics"]["steps"] > 0, "metrics counted")
    check(len(base["notes"]) > 0 and len(base["plan"]) == 1, "notes collected, single sub-question")
    check(not any("bad.example" in n["url"] for n in base["notes"]), "failed scrape skipped")
    print("planner")
    check(len(planner["plan"]) == 3, "3 sub-questions planned")
    check(planner["metrics"]["replanned"] == 1, "re-plan happened once and changed the plan")
    print("critic")
    check(critic["metrics"]["critic_rounds"] == 1, "critic found issues, redrafted once, then stopped")
    check("REVISED" in critic["report"], "final answer is the revised draft")
    print("compact")
    check(compact["metrics"]["peak_in"] < base["metrics"]["peak_in"], "peak prompt smaller than baseline")
    check(compact["metrics"]["tokens_total"] < base["metrics"]["tokens_total"], "total tokens lower than baseline")
    print("schema")
    check(schema["report_json"] is not None and len(schema["report_json"]["claims"]) >= 3, "validated structure returned")
    check(schema["metrics"]["schema_retries"] == 1, "invalid first attempt was retried with the error")
    print("multi")
    check(len(multi["plan"]) == 3 and multi["metrics"]["n_pages"] > 0, "parallel researchers produced pages")
    events = [json.loads(l) for l in open("trace.jsonl")]
    check(any(e["event"] == "url_skipped_duplicate" for e in events), "duplicate URL read only once across researchers")
    print("combined")
    check(combo["report_json"] is not None and combo["metrics"]["critic_rounds"] == 1, "all four flags work together")

    print("evaluate.py")
    qfile = os.path.join(tmp, "q.json")
    json.dump(["question one?", "question two?"], open(qfile, "w"))
    argv = ["evaluate.py", "--questions", qfile, "--n", "2", "--variants",
            "baseline,critic,schema", "--out", "res.jsonl"]
    sys.argv = argv
    agents.make_llm = lambda name=None: None
    evaluate.make_llm = agents.make_llm
    with quiet:
        evaluate.main()
    n1 = len(open("res.jsonl").readlines())
    check(n1 == 6, "6 runs recorded (3 variants x 2 questions)")
    with quiet:
        evaluate.main()
    check(len(open("res.jsonl").readlines()) == n1, "re-running resumes without repeating work")
    check(os.path.exists("results.md") and os.path.exists("results.csv"), "results tables written")
    print(open("results.md").read())
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
