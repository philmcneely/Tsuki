"""Turns a `tsuki collect` run of broad50_prompts.jsonl on the BASE model into a `--base-eval`
JSON for the dream: one canary per prompt (its first sample with any output). A cut-off answer is
kept too: the dream only uses the start of each canary answer, and it is still the base output.

  python -I make_base_eval.py <collect_out.jsonl> <out.json>
"""
import json
import sys

src, out = sys.argv[1], sys.argv[2]
results, skipped = [], []
for line in open(src, encoding="utf-8"):
    r = json.loads(line)
    for s in r["samples"]:
        resp = s.get("response") or {}
        fr = s.get("finish_reason") or resp.get("finish_reason")
        content = s.get("content") or resp.get("content") or ""
        tcs = s.get("tool_calls") or resp.get("tool_calls") or []
        rc = s.get("reasoning_content") or resp.get("reasoning_content") or ""
        if fr in ("stop", "tool_calls", "length") and (content.strip() or tcs or rc.strip()):
            results.append({
                "passed": True,
                "source": r["task_id"],
                "messages": r["messages"],
                "tools": r.get("tools") or [],
                "reasoning_content": s.get("reasoning_content") or resp.get("reasoning_content") or "",
                "content": content,
                "tool_calls": tcs,
            })
            break
    else:
        skipped.append(r["task_id"])
json.dump({"results": results}, open(out, "w", encoding="utf-8"), ensure_ascii=False)
print(f"{len(results)} canaries -> {out}; skipped {skipped}")
