#!/usr/bin/env python3
"""Generation speed of Qwen3.8-Flash-Next on the Strix Halo when the model is larger than memory.

Runs ON the Strix Halo (standard library only), from ~/lcmoe-work:

  python3 strix_paging_bench.py --quick     # 2 prompts, 40 tokens, Q4 on CPU only
  python3 strix_paging_bench.py             # all configurations, ~1 hour

Configurations, each generating from the same prompts with llama-completion
(llama.cpp 918fe468d, built in the Vulkan container):
  q4-gpu    Q4 GGUF, all layers on the GPU, loaded into memory     (how the machine runs today)
  q4-cpu    Q4 GGUF, CPU only, memory-mapped                       (fits in memory: CPU baseline)
  q8-cpu    Q8 GGUF (163 GB), CPU only, memory-mapped              (larger than memory: the kernel pages weights)

For q8-cpu the prompts are run twice: pass 1 starts with a cold page cache,
pass 2 repeats them with whatever the kernel kept. Disk bytes read are taken
from /proc/diskstats around each run.

Output: paging_bench[_quick].json (copy to results/strix_paging_bench.json on the main PC)
"""
import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

WORK = Path.home() / "lcmoe-work"
IMAGE = "docker.io/kyuz0/amd-strix-halo-toolboxes:vulkan-radv"
MODELS = {
    "q4": (Path.home() / "models/halogen/huihui-qwen3.8-flash-next-abliterated-v2-unsloth-ud-q4_k_xl-v2-ud-q4_k_xl"
           / "unsloth-UD-Q4_K_XL-V2", "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"),
    "q8": (WORK / "models/q8", "Qwen3.8-Flash-Next-Q8_0-00001-of-00002.gguf"),
}
CONFIGS = {
    "q4-gpu": ("q4", ["-ngl", "999", "-fa", "on", "--load-mode", "none"]),
    "q4-cpu": ("q4", ["-ngl", "0", "--device", "none", "--load-mode", "mmap"]),
    "q8-cpu": ("q8", ["-ngl", "0", "--device", "none", "--load-mode", "mmap"]),
}
N_LAYERS = 48
for _n in (8, 10, 12, 14, 16, 20, 24):
    # Q8 with everything on the GPU except the n-gram table and the experts of the last _n layers, which stay
    # memory-mapped on the CPU side (2.67 GB of experts per layer; the GPU side then holds about
    # 5.5 + 2.67 * (48 - _n) GB)
    _layers = "|".join(str(i) for i in range(N_LAYERS - _n, N_LAYERS))
    CONFIGS[f"q8-hyb{_n}"] = ("q8", ["-ngl", "999", "-fa", "on", "--load-mode", "mmap", "-ot",
                                     f"blk\\.({_layers})\\.ffn_(gate|up|down)_exps\\.weight=CPU,per_layer_token_embd=CPU"])
# Q4 on the GPU with only the n-gram lookup table left memory-mapped on the CPU side
CONFIGS["q4-gpu-tablecpu"] = ("q4", ["-ngl", "999", "-fa", "on", "--load-mode", "mmap", "-ot", "per_layer_token_embd=CPU"])
PROMPT_IDS = [0, 75, 150, 225, 1, 76, 151, 226]       # code, math, prose, chat, twice (phase2_prompts.txt order)
DISK = "nvme0n1"


def disk_read_bytes():
    for line in Path("/proc/diskstats").read_text().splitlines():
        f = line.split()
        if f[2] == DISK:
            return int(f[5]) * 512
    return 0


def meminfo():
    m = dict(l.split(":") for l in Path("/proc/meminfo").read_text().splitlines())
    return {k: int(m[k].split()[0]) / 1e6 for k in ("MemAvailable", "Cached", "SwapFree")}   # GB


def drop_model_cache(model):
    d, _ = MODELS[model]
    for f in d.glob("*.gguf"):
        fd = os.open(f, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)


def run(config, prompt, n_predict, tag):
    model, flags = CONFIGS[config]
    d, first = MODELS[model]
    (WORK / "bench_prompt.txt").write_text(prompt)
    cmd = ["podman", "run", "--rm", "--name", "lcmoe-bench", "--device", "/dev/dri", "--group-add", "keep-groups",
           "--security-opt", "seccomp=unconfined", "-v", f"{d}:/model:ro", "-v", f"{WORK}:/work", IMAGE,
           "/work/llama.cpp/build/bin/llama-completion", "-m", f"/model/{first}", "-f", "/work/bench_prompt.txt",
           "-n", str(n_predict), "-no-cnv", "--temp", "0", "--seed", "0", "-c", "2048", "--no-display-prompt", *flags]
    r0, t0 = disk_read_bytes(), time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    wall, read = time.time() - t0, disk_read_bytes() - r0
    log = p.stderr + p.stdout
    (WORK / "bench_logs").mkdir(exist_ok=True)
    (WORK / "bench_logs" / f"{tag}.log").write_text(log)
    out = {"config": config, "tag": tag, "returncode": p.returncode, "wall_s": round(wall, 1),
           "disk_read_gb": round(read / 1e9, 2), **{f"after_{k}_gb": round(v, 1) for k, v in meminfo().items()}}
    for key, pat in (("prompt", r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens"),
                     ("gen", r"\beval time =\s*([\d.]+) ms /\s*(\d+) (?:runs|tokens)"),
                     ("load", r"load time =\s*([\d.]+) ms()")):
        m = re.findall(pat, log)
        if m:
            ms, n = float(m[-1][0]), int(m[-1][1] or 0)
            out[f"{key}_ms"] = ms
            if n:
                out[f"{key}_tokens"], out[f"{key}_tok_s"] = n, round(1000 * n / ms, 2)
    if "gen_tokens" in out:
        out["disk_read_mb_per_gen_token"] = round(read / 1e6 / out["gen_tokens"], 1)
    print(json.dumps(out), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--configs", default="q4-gpu,q4-cpu,q8-cpu")
    ap.add_argument("--n-predict", type=int, default=150)
    ap.add_argument("--prompt-chars", type=int, default=600)
    ap.add_argument("--prompt-ids", help="comma-separated rows of phase2_prompts.txt (default: 8 fixed ones)")
    ap.add_argument("--passes", type=int, help="times the prompts are run (default: 2 for q8-cpu, else 1)")
    ap.add_argument("--keep-cache", action="store_true", help="do not drop the model from the page cache first")
    ap.add_argument("--out", default="paging_bench")
    args = ap.parse_args()
    texts = (WORK / "phase2_prompts.txt").read_text().split("\n<<<LCMOE-PROMPT>>>\n")
    ids = [int(x) for x in args.prompt_ids.split(',')] if args.prompt_ids else PROMPT_IDS[:2] if args.quick else PROMPT_IDS
    configs = ["q4-cpu"] if args.quick else args.configs.split(",")
    n = 40 if args.quick else args.n_predict
    rows = []
    for c in configs:
        model = CONFIGS[c][0]
        passes = args.passes or (2 if c.startswith("q8") else 1)
        if c != "q4-gpu" and not args.keep_cache:
            drop_model_cache(model)      # start each CPU configuration cold
        use = ids[:3] if c == "q4-gpu" and not args.prompt_ids else ids      # every GPU run reloads the whole model
        for ps in range(passes):
            for i in use:
                r = run(c, texts[i][:args.prompt_chars], n, f"{c}_pass{ps + 1}_prompt{i}")
                r.update(prompt_id=i, pass_no=ps + 1)
                rows.append(r)
    info = {"uname": os.uname().release, "cpus": os.cpu_count(), "mem_total_gb": round(
        int(Path("/proc/meminfo").read_text().split()[1]) / 1e6, 1), "n_predict": n,
        "prompt_chars": args.prompt_chars, "args": vars(args), "llama_cpp": "918fe468d", "sampling": "greedy (temp 0)",
        "note": "disk_read_gb is everything read from the NVMe drive during the run, including model loading"}
    out = WORK / (args.out + ("_quick" if args.quick else "") + ".json")
    out.write_text(json.dumps({"info": info, "runs": rows}, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
