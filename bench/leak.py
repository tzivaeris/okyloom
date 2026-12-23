#!/usr/bin/env python3
"""Does card memory grow with requests? Many requests of changing length to a running server, the card's memory after every block.
usage: leak.py URL REQUESTS"""
import os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import speed
folder = speed.__dict__.get("CARD") or max(__import__("glob").glob("/sys/class/drm/card[0-9]/device/mem_info_vram_total"), key=lambda f: int(open(f).read())).rsplit("/", 1)[0]
used = lambda n: int(open(f"{folder}/{n}").read()) / 2**20
random.seed(3); first = None; rates = []
for i in range(int(sys.argv[2]) + 1):
    if i % 25 == 0:
        v = used("mem_info_vram_used"); first = first if first is not None and i > 25 else v
        print(f"{i:4} requests  {v:8.1f} MiB  {v - first:+6.1f}  gtt {used('mem_info_gtt_used'):.0f}  write {sum(rates[-25:]) / max(len(rates[-25:]), 1):.1f}", flush=True)
    t = speed.post(sys.argv[1] + "/v1/chat/completions", {"messages": [{"role": "user", "content": speed.prompt(random.choice([50, 200, 700, 1500, 4000]))}], "max_tokens": random.randint(20, 120),
        "temperature": 0, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}, timeout=200)["timings"]; rates.append(t["predicted_per_second"])
