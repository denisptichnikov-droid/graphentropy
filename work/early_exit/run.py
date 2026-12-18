"""Local Windows/Linux runner for tokenized classification. Results stay on this computer."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import argparse
import hashlib
import json
import platform
import sys
import zipfile
from datetime import datetime
from time import perf_counter as clock
import numpy as np
import torch

from check import check
from samples import data, N, M, T, START, TASKS, HERE, CACHE, read_samples, digest
from engine import Engine, TIMED, collect, predict
from gates import BUDGET, GRID, fit, calibrate, mount, replay
from scores import report, summarize


def log(*a):
    print(*a, flush=True)


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)


def devices(arg, half):
    names = ["cpu"]
    ok = torch.cuda.is_available()
    if arg in ("both", "cuda") and not ok:
        raise RuntimeError("CUDA requested but unavailable. Inspect torch build and driver.")
    if arg != "cpu" and ok:
        # Probe both matmul and synchronization before committing to a GPU run.
        a = torch.ones((16,16), device="cuda")
        assert (a @ a).sum().item() == 4096
        if arg == "cuda":
            names = []
        names.append("cuda")
    if half:
        if "cuda" not in names:
            raise RuntimeError("--fp16 needs an available CUDA device")
        names.append("cuda_fp16")
    return names


def metadata(names):
    result = dict(python=sys.version.split()[0], torch=str(torch.__version__),
                  numpy=np.__version__, platform=platform.system(), arch=platform.machine(),
                  torch_threads=torch.get_num_threads(), cuda_build=torch.version.cuda,
                  cuda_visible=torch.cuda.is_available(), devices=names, weights_sha256=data.SHA,
                  budget=BUDGET, source_sha256={})
    if "cuda" in names:
        p = torch.cuda.get_device_properties(0)
        result["gpu"] = dict(name=p.name, vram_bytes=p.total_memory,
                             capability=[p.major,p.minor])
    paths = sorted(HERE.glob("*.py"))+[HERE.parent/"shared"/n for n in ("data.py","basis.py")]
    paths.append(HERE.parent/"routing"/"gpt2.py")
    for path in paths:
        result["source_sha256"][path.relative_to(HERE.parent).as_posix()] = (
            hashlib.sha256(path.read_bytes()).hexdigest())
    return result


def verify(net, numpy_ref):
    ids = np.array([[123,987,50256,0],[22,77,18,50256]], dtype=np.int64)
    lengths = np.array([3,4], dtype=np.int64)
    a = collect(net, ids, lengths)
    x = numpy_ref.w["wte.weight"][ids]+numpy_ref.w["wpe.weight"][:ids.shape[1]]
    errors = []
    for j in range(12):
        x = numpy_ref.layer(x,j).astype("f", copy=False)
        numpy_ref.cache.clear()
        if j in (5,8,11):
            v = data.norm(x[np.arange(len(ids)), lengths-1])*numpy_ref.gamma + numpy_ref.beta
            diff = a[:,len(errors)] - v
            rel = float(np.linalg.norm(diff)/max(np.linalg.norm(v),1e-8))
            errors.append(rel)
            assert rel < (.06 if net.w["wte.weight"].dtype == torch.float16 else .003), errors
    log("PASS GPT-2 reference relative errors", net.device, errors)
    return errors


def bank(net, task, ids, lengths, meta, info):
    # The reference pass is always float32. Never charge cache replay as live inference.
    tag = [meta["digest"], data.SHA, str(net.device), info["torch"], info["source_sha256"]["early_exit/engine.py"]]
    key = hashlib.sha256(json.dumps(tag).encode()).hexdigest()[:20]
    fn = CACHE / (task + "-" + key + ".npz")
    if fn.exists():
        with np.load(fn, allow_pickle=False) as z:
            features = z["features"]
            assert digest(features) == str(z["digest"].item())
            elapsed = float(z["seconds"].item())
        hit = True
    else:
        net.sync()
        start = clock()
        features = collect(net, ids, lengths)
        net.sync()
        elapsed = clock()-start
        tmp = fn.with_suffix(".tmp.npz")
        np.savez(tmp, features=features, digest=digest(features), seconds=elapsed)
        tmp.replace(fn)
        hit = False
    assert features.shape == (len(ids), 3, 768) and np.isfinite(features).all()
    return features, dict(cache_hit=hit, original_extraction_s=elapsed, key=key)


def live(net, fitted, cuts, ids, lengths, y, ref, seed, reps, n):
    # All methods deploy the same frozen heads. Include gateway and D2H in each measurement.
    heads = mount(fitted, net.device)
    def forward(mode, size, count):
        return predict(net, ids[:count], lengths[:count], size, heads, mode, cuts.get(mode, {}))
    live_out, times, parity, first_pass = {}, {}, {}, {}
    classes = fitted[12]["w"].shape[1]
    rng = np.random.default_rng(seed)
    for mode in TIMED:
        forward(mode, 32, 32)
    net.sync()
    for mode in rng.permutation(TIMED).tolist():
        start = clock()
        pred = forward(mode, 32, len(y))
        net.sync()
        first_pass[mode] = clock()-start
        live_out[mode] = pred
        parity[mode] = dict(prediction_changes=int((ref[mode][0] != pred[0]).sum()),
                            depth_changes=int((ref[mode][1] != pred[1]).sum()))
    log("  live fresh B32 complete", {k:round(v,2) for k,v in first_pass.items()})
    for size in (1,32):
        samples = {mode:dict(n=n, seconds=[], peak_allocated_bytes=[], changed_vs_b32=[])
                   for mode in TIMED}
        for mode in TIMED:
            forward(mode, size, size)
        net.sync()
        for rep in range(reps):
            for mode in rng.permutation(TIMED).tolist():
                if net.device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(net.device)
                net.sync()
                start = clock()
                out = forward(mode, size, n)
                net.sync()
                elapsed = clock()-start
                rec = samples[mode]
                rec["seconds"].append(elapsed)
                rec["changed_vs_b32"].append(int((out != live_out[mode][:,:n]).any(axis=0).sum()))
                if net.device.type == "cuda":
                    rec["peak_allocated_bytes"].append(torch.cuda.max_memory_allocated(net.device))
            log("  timed", net.device, "batch", size, rep+1, "/", reps)
        times[str(size)] = samples
    return dict(quality=report(y,live_out,classes,seed), times=times, replay_check=parity,
                first_pass_s=first_pass,
                outputs={k:out.tolist() for k,out in live_out.items()})


def run_task(name, sample, model, info, index):
    ids, lengths, labels, meta = sample
    seed = 91013 + index
    log("Preparing",name)
    features, cost = bank(model, name, ids, lengths, meta, info)
    log("  reference features",cost)
    fitted, training = fit(features[:N+M], labels[:N+M])
    heads = mount(fitted, "cpu")
    calibration = features[N+M:START]
    start = clock()
    cuts = calibrate(heads, calibration)
    calibration_ms = 1000*(clock()-start)
    fresh = slice(START,START+T)
    old = slice(START+T,None)
    y = labels[fresh]
    classes = len(meta["classes"])
    ref = replay(heads, features[fresh], cuts)
    result = dict(split=meta, gold_fresh=y.tolist(), setup=cost,
                  train_counts=np.bincount(labels[:N]).tolist(),
                  calibration_counts=np.bincount(labels[N+M:START]).tolist(),
                  fit=training, all_gate_calibration_ms=calibration_ms, cuts=cuts,
                  replay_budgets={}, live={})
    for fraction in GRID:
        thresholds = cuts if fraction == BUDGET else calibrate(heads, calibration, fraction)
        out = ref if fraction == BUDGET else replay(heads, features[fresh], thresholds)
        result["replay_budgets"][str(fraction)] = report(y,out,classes,seed)
    result["previous_test_replay"] = report(labels[old], replay(heads,features[old],cuts),classes,seed+20)
    return result, fitted, cuts, ref


def render(summary, tasks):
    lines = ["# GPT-2 early exits", "",
             "Fresh holdout, 768 texts per task. Quality uses live batches of 32.",
             "Times cover token IDs to labels, including routing and transfers.", ""]
    for name, row in summary.items():
        lines.extend(["## "+name, "",
          "|Mode|Accuracy %|Macro-F1 %|Depth|B1 texts/s|B32 texts/s|B32 saved vs Full %|",
          "|---|---:|---:|---:|---:|---:|---:|"])
        for k,r in row["methods"].items():
            b1,b32 = r["timing"]["1"], r["timing"]["32"]
            lines.append(f"|{k}|{r['accuracy_pct']:.2f}|{r['macro_f1_pct']:.2f}|{r['mean_depth']:.2f}|"
                         f"{b1['texts_per_second']:.2f}|{b32['texts_per_second']:.2f}|{b32['saved_vs_full_pct']:.2f}|")
        lines.extend(["", "|Task|Green vs Full pp|Lower 95% pp|Green vs Margin pp|Green vs KNN pp|Exits 6/9/12|",
                      "|---|---:|---:|---:|---:|---|"])
        for task,t in tasks.items():
            q = t["live"][name]["quality"]["Green"]
            v = q["vs"]
            lines.append(f"|{task}|{v['Full']['change_pp']:.2f}|{v['Full']['lower95_pp']:.2f}|"
                         f"{v['Margin']['change_pp']:.2f}|{v['KNN']['change_pp']:.2f}|{q['depths']}|")
        lines.append("")
        for k,c in row["checks"].items():
            lines.append(f"- {k} meets both Full criteria at B32 = {c['primary_b32']}")
        lines.extend(["", "Meeting the Full criteria alone does not establish an advantage over Margin or KNN.", ""])
    return "\n".join(lines)+"\n"


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("auto","cpu","cuda","both"), default="auto")
    parser.add_argument("--fp16", action="store_true", help="Also test CUDA half-precision transformer")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--timed", type=int, default=96)
    parser.add_argument("--verify-only", action="store_true", help="Real weights parity without downloading text")
    args = parser.parse_args()
    if args.reps < 3 or args.timed not in range(96,T+1,32):
        parser.error("Use >=3 repeats and a multiple of 32 between 96 and 768")
    if not __debug__:
        raise RuntimeError("Assertions required")
    check()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    names = devices(args.device, args.fp16)
    info = metadata(names)
    log("Backends",names,info.get("gpu","CPU only"),"torch",info["torch"])
    raw = data.Cached()
    info["reference_errors"] = {}
    def engine(name):
        dev = "cpu" if name == "cpu" else "cuda"
        typ = torch.float16 if name == "cuda_fp16" else torch.float32
        net = Engine(raw.w,dev,dtype=typ)
        info["reference_errors"][name] = verify(net, raw)
        return net
    if args.verify_only:
        for name in names:
            engine(name)
        return
    root = HERE/"_runs"/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    root.mkdir(exist_ok=False, parents=True)
    log("Run directory",root)
    samples = read_samples()
    tasks, prepared = {}, {}
    info["args"] = vars(args)
    info["reference_device"] = names[0]
    net = engine(names[0])
    for i,task in enumerate(TASKS):
        t,*context = run_task(task, samples[task], net, info, i)
        tasks[task], prepared[task] = t, context
        save(root/"measurements.json",dict(environment=info,tasks=tasks))
    # Only one copy of the transformer on the GPU at a time.
    for j,name in enumerate(names):
        if j:
            del net
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            net = engine(name)
        for i,task in enumerate(TASKS):
            log("Benchmark",task,name)
            fitted,cuts,ref = prepared[task]
            ids,lens,y,_ = samples[task]
            s = slice(START, START+T)
            tasks[task]["live"][name] = live(net,fitted,cuts,ids[s],lens[s],y[s],ref,
                                               91013+i,args.reps,args.timed)
            save(root/"measurements.json",dict(environment=info,tasks=tasks))
    summary = summarize(tasks)
    save(root/"summary.json",summary)
    md = render(summary,tasks)
    (root/"report.md").write_text(md, encoding="utf-8")
    log(md)
    path = root/"graphentropy-exit-results.zip"
    members = ("measurements.json","summary.json","report.md")
    with zipfile.ZipFile(path, "x", zipfile.ZIP_DEFLATED) as z:
        for n in members:
            z.write(root/n,n)
    with zipfile.ZipFile(path) as z:
        assert set(z.namelist()) == set(members)
        for n in members:
            assert z.read(n) == (root/n).read_bytes()
    log("PASS ZIP",path)


if __name__ == "__main__":
    main()
