#!/usr/bin/env python3
"""Start the server again and again and catch a start that hangs: what each thread waits on, its log and the card.
usage: startup.py OUT.jsonl MODELS.json NAME COUNT [extra arguments...]"""
import collections, glob, json, os, signal, subprocess, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import speed
out, models, name, count, extra = sys.argv[1], json.load(open(sys.argv[2])), sys.argv[3], int(sys.argv[4]), sys.argv[5:]
m = next(x for x in models if x["name"] == name); times, hangs = [], 0
def read(f):
    try: return open(f).read().strip()
    except Exception as x: return type(x).__name__
for i in range(count):
    env = dict(os.environ, GGML_CUDA_DISABLE_GRAPHS="1", LD_LIBRARY_PATH=f"{speed.OKY}:{speed.ROCM}/_rocm_sdk_core/lib:{speed.ROCM}/_rocm_sdk_libraries_gfx110X_dgpu/lib")
    path = os.path.join(os.path.dirname(out), "logs", "startup.log"); t0 = time.time()
    p = subprocess.Popen([f"{speed.OKY}/llama-server", "-m", m["gguf"], "--host", "127.0.0.1", "--port", str(speed.PORT), "-c", "40960", "-ctk", "q8_0", "-ctv", "q8_0",
        "-fa", "on", "--fit", "on", "--moe-cache-fit", "-fitt", "2048", "-np", "1", "--jinja", "--threads", "16", "--no-webui"] + m.get("oky_args", []) + extra,
        env=env, stdout=open(path, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    state = "hang"
    while time.time() - t0 < 60:
        try: urllib.request.urlopen(f"http://127.0.0.1:{speed.PORT}/health", timeout=3); state = "ok"; break
        except Exception:
            if p.poll() is not None: state = f"exit {p.returncode}"; break
            time.sleep(0.5)
    row = dict(n=i + 1, state=state, s=round(time.time() - t0, 1))
    if state == "ok": times.append(row["s"])
    else:
        hangs += 1; T = glob.glob(f"/proc/{p.pid}/task/*")
        row.update(threads=collections.Counter((read(t + "/comm"), read(t + "/wchan"), read(t + "/stat").rsplit(")", 1)[-1][:2].strip()) for t in T).most_common(12).__repr__(),
                   card_mib=speed.card_mib(), log=open(path, errors="ignore").read()[-600:])
        a = [read(t + "/stat").rsplit(")", 1)[-1].split()[11:13] for t in T]; time.sleep(3); b = [read(t + "/stat").rsplit(")", 1)[-1].split()[11:13] for t in T]
        row["busy_threads"] = sum(x != y for x, y in zip(a, b))
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
        try: p.wait(30)
        except Exception: os.killpg(p.pid, signal.SIGKILL); p.wait(20); row["killed"] = True
    time.sleep(1); open(out, "a").write(json.dumps(row) + "\n")
    if state != "ok": print(json.dumps(row), flush=True)
print("starts", count, "not ok", hangs, "ok median s", sorted(times)[len(times) // 2] if times else None, "max", max(times, default=None))
