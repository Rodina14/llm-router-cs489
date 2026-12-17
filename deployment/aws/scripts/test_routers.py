import json, time, urllib.request
QS = [("MC", "What is the capital of France?\nA) Paris\nB) Rome\nC) Oslo\nD) Madrid"),
      ("MATH", "Tom has 5 apples, buys 7 more, then gives 3 away. How many apples does he have?")]
for host in ("baseline-router", "proposed-router"):
    with urllib.request.urlopen(f"http://{host}:8000/health", timeout=10) as r:
        print(host, "health:", r.read().decode())
    for name, q in QS:
        req = urllib.request.Request(f"http://{host}:8000/predict",
                                     data=json.dumps({"question": q}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as r:
            res = json.load(r)
        print(f"{host} | {name} | model={res['selected_model']} | router={res['router_latency_ms']:.2f}ms"
              f" | inference={res['inference_latency_seconds']:.2f}s | total={res['total_latency_seconds']:.2f}s"
              f" | answer={res['answer'][:70]!r}")
