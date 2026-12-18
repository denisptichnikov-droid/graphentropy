"""Replay the value-of-continuation hypothesis on the existing local GPT-2 cache."""
import os
for env in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[env] = "2"
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter as clock
import zipfile
import numpy as np
import torch

from value import train_models, describe, apply, fit_heads, predictions
from evaluation import evaluate, summarize
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"early_exit"))
from samples import digest, TASKS, N, M, T, START
import gates

SEEDS = (2411, 2789, 3253, 4259, 5107)
DEPTH = (6,9,12)


def read_cache(cache, prior, task):
    # No call to read_samples(), bank(), prepare() or a weight loader.
    old = prior["tasks"][task]
    key = old["setup"]["key"]
    assert len(key) == 20 and all(c in "0123456789abcdef" for c in key)
    with np.load(cache/"samples-v1.npz",allow_pickle=False) as z:
        ids = z[task+"_ids"]
        length = z[task+"_lengths"]
        y = z[task+"_y"]
        meta = json.loads(z[task+"_meta"].item())
    assert meta == old["split"] and meta["digest"] == digest(ids,length,y)
    assert meta["split_sizes"] == [384,128,256,768,768]
    assert y.shape == (START+2*T,) and ids.shape == (len(y),48)
    assert np.array_equal(y[START:START+T],old["gold_fresh"])
    assert np.all(ids[np.arange(len(y)),length-1] == 50256)
    assert len({r[:n].tobytes() for r,n in zip(ids,length)}) == len(y)
    env = prior["environment"]
    tag = [meta["digest"],env["weights_sha256"],env["reference_device"],env["torch"],
           env["source_sha256"]["early_exit/engine.py"]]
    assert hashlib.sha256(json.dumps(tag).encode()).hexdigest()[:20] == key
    with np.load(cache/f"{task}-{key}.npz",allow_pickle=False) as z:
        x = z["features"]
        sha = digest(x)
        assert sha == z["digest"].item()
    assert x.shape == (len(y),3,768) and x.dtype == np.float32
    assert np.isfinite(x).all()
    return x,y,dict(features_sha=sha,sample_sha=meta["digest"],classes=meta["classes"])


def frozen(x,y,prior_task):
    # Refit the exact original heads; compare to the 6 logged policies.
    fitted,_ = gates.fit(x[:N+M],y[:N+M])
    heads = gates.mount(fitted,"cpu")
    cuts = gates.calibrate(heads,x[N+M:START])
    out = gates.replay(heads,x[START:START+T],cuts)
    logged = prior_task["live"]["cpu"]["outputs"]
    assert set(logged) == {"D6","D9","Full","Margin","KNN","Green"}
    for m in logged:
        np.testing.assert_array_equal(out[m],logged[m],err_msg="prior replay "+m)
    prediction = np.column_stack([heads[d].predict(torch.from_numpy(x[N+M:,j])).numpy()
                                  for j,d in enumerate(DEPTH)])
    for j,k in enumerate(("D6","D9","Full")):
        np.testing.assert_array_equal(prediction[START-N-M:START-N-M+T,j],logged[k][0])
    # Verify the variable-size implementation used for cross-fitting on the full train.
    own = fit_heads(x[:N],y[:N],x[N:N+M],y[N:N+M])
    np.testing.assert_array_equal(predictions(own,x[N:N+M]),
                                  np.column_stack([heads[d].predict(torch.from_numpy(
                                      x[N:N+M,j])).numpy() for j,d in enumerate(DEPTH)]))
    baselines = []
    for j,d in enumerate(DEPTH[:2]):
        u = torch.from_numpy(x[N+M:,j])
        baselines.append({m:-heads[d].score(u,m)[1].numpy().astype("d")
                          for m in ("Margin","KNN","Green","Permuted")})
    pars = [{k:fitted[d][k].astype("f") for k in ("mu","sd","bias","w")} for d in DEPTH]
    return pars,prediction,baselines


def one_seed(x,y,heads,pred,old_rules,seed):
    start = clock()
    model,change,fold = train_models(x[:N],y[:N],x[N:N+M],y[N:N+M],seed)
    fit_seconds = clock()-start
    costs,all_scores = [],[]
    for j in (0,1):
        f,profile = describe(j,heads,x[:N],y[:N],change,x[N+M:,:j+1])
        scores = apply(model[j],f)
        scores.update(old_rules[j])
        all_scores.append(scores)
        costs.append(profile)
    def take(section):
        return [{m:v[section] for m,v in group.items()} for group in all_scores]
    cal = take(slice(0,START-N-M))
    stats = dict(seed=seed,fit_seconds=fit_seconds,feature_timings=costs,
                 folds=fold.tolist(),oof_gains=change.astype(int).tolist())
    for k,name in enumerate(("fresh","previous")):
        begin = START+k*T
        which = slice(begin-N-M,begin-N-M+T)
        stats[name] = evaluate(y[begin:begin+T],pred[which],cal,take(which),
                               int(y[:N].max())+1)
    if seed == SEEDS[0]:
        stats["scores"] = [{m:v.tolist() for m,v in group.items()} for group in all_scores]
    return stats


def reduce_seed(s):
    # Preserve the predictions of the primary run; retain metrics for every sensitivity run.
    slim = {}
    for name in ("fresh","previous"):
        slim[name] = {}
        for regime in ("at9_quota","at9_calibrated","both_quota","both_calibrated"):
            slim[name][regime] = {m:[v["accuracy_pct"],v["macro_f1_pct"],v["mean_depth"]]
                                  for m,v in s[name][regime]["policies"].items()}
        slim[name]["diagnostics"] = s[name]["diagnostics"]
    return dict(seed=s["seed"],results=slim,fit_seconds=s["fit_seconds"],
                feature_timings=s["feature_timings"])


def fold_check(tasks):
    result = {}
    for split in ("fresh","previous"):
        result[split] = {}
        for i,seed in enumerate(SEEDS):
            deltas = []
            for t in tasks.values():
                p = t[split]["at9_quota"]["policies"]
                if i == 0:
                    delta = p["Geo"]["accuracy_pct"]-p["LocalKNN"]["accuracy_pct"]
                else:
                    other = t["sensitivity"][i-1]
                    assert other["seed"] == seed
                    r = other["results"][split]["at9_quota"]
                    delta = r["Geo"][0]-r["LocalKNN"][0]
                deltas.append(delta)
            result[split][seed] = dict(by_task_pp=deltas,mean_pp=float(np.mean(deltas)))
    return result


def write_json(path,obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n","utf8")
    tmp.replace(path)


def render(result, tasks):
    rows = ["# GPT-2. Польза продолжения после девятого блока","",
            "Первый запуск с фиксированным разбиением. Сравнение по кэшу, без замера GPT-2.",
            "Оба контроля ранее просматривались. Все сравнения поисковые.",""]
    for split,name in (("fresh","Новый контроль прошлого опыта"),("previous","Первоначальный тест")):
        table = result[split]["at9_quota"]
        rows += ["## "+name, "",
                 "| Метод | Accuracy, % | Macro-F1, % | Блоков | Recall редкого класса Amazon, % |",
                 "|---|---:|---:|---:|---:|"]
        for m,v in table["means"].items():
            amazon = tasks["amazon_counterfactual_en"][split]["at9_quota"]["policies"][m]
            rare = int(np.argmin(np.sum(amazon["matrix"],axis=1)))
            recall = amazon["recall"][rare]
            rate = "—" if recall is None else f"{100*recall:.2f}"
            rows.append(f"| {m} | {v['accuracy_pct']:.2f} | {v['macro_f1_pct']:.2f} | {v['mean_depth']:.2f} | {rate} |")
        rows += ["","| Пара | Разность, п. п. | 95% интервал | Выигрыши / потери |",
                 "|---|---:|---:|---:|"]
        for k,r in table["comparisons"].items():
            lo,hi = r["ci95_pp"]
            rows.append(f"| {k} | {r['change_pp']:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {r['wins']} / {r['losses']} |")
        diff = result[split]["mse_geo_minus_local_knn"]
        left,right = diff["ci95"]
        rows += ["",f"Разность MSE между Geo и LocalKNN на общих примерах девятого блока {diff['mean']:+.6f} [{left:+.6f}, {right:+.6f}]. Отрицательная разность в пользу Geo."]
        rows += ["","Разность Geo и LocalKNN по пяти разбиениям train, п. п.","",
                 ", ".join(f"{r['mean_pp']:+.3f}" for r in result["fold_check"][split].values()),""]
    return "\n".join(rows)+"\n"


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--measurements",type=Path,required=True)
    parser.add_argument("--check-only",action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O")
    torch.set_num_threads(2)
    raw = args.measurements.read_bytes()
    prior = json.loads(raw.decode("utf-8-sig"))
    assert set(prior["tasks"]) == set(TASKS)
    banks = {}
    for t in TASKS:
        x,y,meta = read_cache(args.cache,prior,t)
        banks[t] = (x,y,meta,*frozen(x,y,prior["tasks"][t]))
        print("PASS hashes and six-policy replay",t,x.shape,flush=True)
    if args.check_only:
        return
    root = HERE/"_runs"/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    root.mkdir(exist_ok=False,parents=True)
    print("Run directory",root,flush=True)
    tasks = {}
    payload = dict(source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sorted(HERE.glob("*.py"))},
                   original_sha256=hashlib.sha256(raw).hexdigest(),
                   python=sys.version.split()[0],torch=str(torch.__version__),numpy=np.__version__,
                   tasks=tasks)
    for t in TASKS:
        x,y,meta,heads,pred,old = banks[t]
        for j,seed in enumerate(SEEDS):
            print("Cross-fit",t,seed,flush=True)
            out = one_seed(x,y,heads,pred,old,seed)
            if j == 0:
                tasks[t] = dict(out,meta=meta,sensitivity=[])
            else:
                tasks[t]["sensitivity"].append(reduce_seed(out))
            write_json(root/"details.json",payload)
    result = summarize(tasks)
    result["fold_check"] = fold_check(tasks)
    write_json(root/"summary.json", result)
    report = render(result,tasks)
    (root/"report.md").write_text(report,"utf8")
    files = ("details.json","summary.json","report.md")
    package = root/"graphentropy-continuation.zip"
    with zipfile.ZipFile(package,"x",zipfile.ZIP_DEFLATED) as z:
        for file in files:
            z.write(root/file,file)
    with zipfile.ZipFile(package) as z:
        assert set(z.namelist()) == set(files)
        for file in files:
            assert z.read(file) == (root/file).read_bytes()
    print("Geo - LocalKNN",result["fresh"]["at9_quota"]["comparisons"]["Geo-LocalKNN"])
    print("PASS ZIP",package,flush=True)


if __name__ == "__main__":
    main()
