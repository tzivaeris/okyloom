#!/usr/bin/env python3
"""How long a chat waits when it goes on, as an agent's does: each turn adds a new piece of code of about 60 to 2500 tokens and gets one sentence back.
Then it returns to earlier points of a chat (the same message again, an edited one, a reply that was shortened) and asks for a name that must still be known.
usage: turns.py OUT.jsonl MODELS.json TAG [names...]   OKYLOOM: another okyloom command to compare with"""
import json, os, statistics as st, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edits, speed
SIZES, CODE = (60, 250, 700, 1500, 2500), speed.TEXT[20000:]
SYSTEM = {"role": "system", "content": "You are a coding agent. Answer in one short sentence."}

def chat(messages, n=160):
    r = speed.post(f"http://127.0.0.1:{speed.PORT}/v1/chat/completions", {"messages": messages, "max_tokens": n, "temperature": 0, "seed": 1, "cache_prompt": True,
        "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}})
    return r["choices"][0]["message"].get("content") or "", r["timings"]

def turns():
    seen, pos, n = {}, 4000, 0
    msgs = [SYSTEM, {"role": "user", "content": "I will show you parts of a file. After each, say in one sentence what it does.\n" + CODE[:pos]}]
    for i in range(5 * len(SIZES) + 1):
        body, t = chat(msgs)
        if i > len(SIZES): seen.setdefault(n, []).append((t["prompt_n"], t["prompt_ms"], t["predicted_per_second"]))   # the first round warms up
        n = SIZES[i % len(SIZES)]; size = int(n * 3.3)
        msgs += [{"role": "assistant", "content": body}, {"role": "user", "content": "Next part:\n" + CODE[pos:pos + size]}]; pos += size
    return {n: dict(prompt_n=st.median(x[0] for x in v), ms=round(st.median(x[1] for x in v)), low=round(min(x[1] for x in v)), high=round(max(x[1] for x in v)),
                    write=round(st.median(x[2] for x in v), 1)) for n, v in sorted(seen.items())}

def returns():
    base = [SYSTEM, {"role": "user", "content": "Here is the start of my file heron.cpp.\n" + CODE[:9000]}]; first = chat(base)[0]
    ask = lambda reply, text: base + [{"role": "assistant", "content": reply}, {"role": "user", "content": text}]
    word = "What is my file called?"; long = "Next part:\n" + CODE[9000:16000] + "\n" + word
    cases = [("next", ask(first, word)), ("again", ask(first, word)), ("edited", ask(first, "Which file did I show you first?")),
             ("shortened", ask(first.split(" ", 2)[-1], long)), ("edited after a long one", ask(first.split(" ", 2)[-1], word))]
    out = {}
    for name, messages in cases:
        body, t = chat(messages); out[name] = dict(knows="heron" in body.lower(), read=t["prompt_n"], ms=round(t["prompt_ms"]))
    return out

if __name__ == "__main__":
    fine = True
    for m in json.load(open(sys.argv[2])):
        if sys.argv[4:] and m["name"] not in sys.argv[4:]: continue
        end = None; row = dict(tag=sys.argv[3], model=m["name"])
        try: ask, end = edits.okyloom(m, m.get("oky_args", [])); ask(speed.SHORT, 64); row["turns"] = turns(); row["returns"] = returns()
        except Exception as x: row["error"] = f"{type(x).__name__}: {x}"[:300]
        finally:
            if end: end()
        fine &= "error" not in row and all(r["knows"] for r in row["returns"].values())
        open(sys.argv[1], "a").write(json.dumps(row) + "\n"); print(json.dumps(row), flush=True)
    sys.exit(0 if fine else 1)
