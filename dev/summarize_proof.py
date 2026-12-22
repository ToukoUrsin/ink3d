"""Summarise burst-proof logs: throughput per phase (median samples/s after warm-up), scaling efficiency, per-GPU
utilisation from nvidia-smi dmon (mean/median sm% per device), data-wait fraction, resume continuity."""
import json, sys, statistics as st
from pathlib import Path
P = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / "proof")
def recs(f):
    out = []
    for line in open(f, errors="ignore"):
        line = line.strip()
        if line.startswith("{") and '"samples_per_s"' in line:
            try: out.append(json.loads(line))
            except Exception: pass
    return out
def dmon(f):
    g = {}
    for line in open(f, errors="ignore"):
        if line.startswith("#") or not line.strip(): continue
        p = line.split()
        try: gpu, sm, mem, fb = int(p[1]), float(p[2]), float(p[3]), float(p[8])
        except Exception: continue
        g.setdefault(gpu, []).append((sm, mem, fb))
    return {k: {"samples": len(v), "sm_mean": round(st.mean(x[0] for x in v), 1), "sm_median": st.median(x[0] for x in v),
                "mem_bw_mean": round(st.mean(x[1] for x in v), 1), "fb_MiB_max": max(x[2] for x in v)} for k, v in sorted(g.items())}
res = {"phases": {}}
base = None
for ph, ng in (("g1", 1), ("g2", 2), ("g4", 4)):
    r = recs(P / f"log_{ph}.txt")
    r = [x for x in r if x["step"] >= 200]
    sps = st.median(x["samples_per_s"] for x in r) if r else None
    if ng == 1: base = sps
    res["phases"][ph] = {"gpus": ng, "steps_logged": len(r), "samples_per_s_median": sps,
                         "speedup": round(sps / base, 2) if sps and base else None,
                         "efficiency": round(sps / base / ng, 2) if sps and base else None,
                         "data_wait_frac_median": st.median(x["data_wait_frac"] for x in r) if r else None,
                         "gpu_util": dmon(P / f"dmon_{ph}.log")}
r1 = recs(P / "log_long_part1.txt"); r2 = recs(P / "log_long_part2.txt")
vals = [json.loads(l) for l in open(P / "run_long" / "log.jsonl") if '"val"' in l]
res["long_run"] = {"part1_last_step": r1[-1]["step"] if r1 else None, "part2_first_step": r2[0]["step"] if r2 else None,
                   "part2_last_step": r2[-1]["step"] if r2 else None,
                   "samples_per_s_median": st.median(x["samples_per_s"] for x in (r1 + r2)[5:]) if len(r1 + r2) > 5 else None,
                   "val": vals, "gpu_util": dmon(P / "dmon_long.log")}
print(json.dumps(res, indent=1))
