import json, time, urllib.request
Q = "What is the capital of France? Answer in one word."
for host, alias in (("small-llm-std", "small-llm"), ("large-llm-std", "large-llm")):
    with urllib.request.urlopen(f"http://{host}:8080/health", timeout=10) as r:
        print(host, "health:", r.read().decode())
    payload = {"model": alias, "messages": [{"role": "user", "content": Q}],
               "temperature": 0, "max_tokens": 128, "stream": False}
    req = urllib.request.Request(f"http://{host}:8080/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as r:
        res = json.load(r)
    print(host, "| answer:", res["choices"][0]["message"]["content"].strip(),
          "| latency: %.2fs" % (time.perf_counter() - t), "| usage:", res.get("usage"))
