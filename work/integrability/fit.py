"""Freeze predictions using only previously published intervention labels."""
import sys
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from features import BASE, CUTS, SIZES, COUNTS, read, table, forecast

B = BASE + ["final_entropy", "final_peak", "collision", "norm_ratio"]
MASS = [f"{lab}_{k}" for lab in ["initial", "last"] for k in CUTS]
OLD = B + MASS + ["independent"]
PATH = ["energy","shear","length","radial"]
SCALE = ["norm_ratio","ln_residual"]
ORDER = ["bracket","strength","swap"]
NULL = ["null_bracket","null_strength"]
FULL = B + MASS + ["weight","independent"]

# (regressors, fixed offset). First group reproduces or strengthens old baselines.
FITS = {
    "basic": (B, None),
    "frozen": (B+["weight"], None),
    "independent": (B+["independent"], None),
    "top": (B+MASS, None),
    "top_frozen": (B+MASS+["weight"], None),
    "top_independent": (OLD, None),
    "both": (FULL, None),
    "both_path": (FULL+PATH, None),
    "matched_top": (MASS[5:]+PATH+SCALE,"normalizer"),
    "matched_frozen": (["frozen_end"]+PATH+SCALE,"normalizer"),
    "potential_path": (PATH+SCALE,"weighted"),
    "potential_only": (SCALE,"weighted"),
    "isotropic_path": (PATH+SCALE,"isotropic"),
    "potential_free": (PATH+SCALE+["last_diag"],"normalizer"),
    "delta_path": (PATH+SCALE,"delta"),
    "plus_order": (PATH+SCALE+ORDER,"weighted"),
    "plus_null": (PATH+SCALE+NULL,"weighted"),
    "plus_bracket": (PATH+SCALE+ORDER[:2],"weighted"),
    "plus_swap": (PATH+SCALE+["swap"],"weighted"),
}


def features(label,tag):
    a=read(f"X_{label}_{tag}.csv")
    a["normalizer"]=-a["vol"]-a["norm_ratio"]
    a["weighted"]=a["last_diag"]+a["normalizer"]
    a["isotropic"]=a["last_phi"]+a["normalizer"]
    a["delta"]=a["last_diag"]-a["initial_diag"]-a["norm_ratio"]
    a["frozen_end"]=a["weight"]+a["vol"]
    return a


def train_data(label):
    a=features(label,"train")
    old=[read(f"../propagate/response_mid{label[:-1]}.csv")]
    if label=="42M":
        old.append(read("../propagate/clean_outcomes.csv"))
    assert np.array_equal(a["id"],np.concatenate([x["id"] for x in old]))
    a["y"]=np.concatenate([x["small"] for x in old])
    return a


def predict(train,test):
    out={"id":test["id"].astype(int),"source":test["source"].astype(int)}
    for name,(columns,offset) in FITS.items():
        train["residual"]=train["y"]-(train[offset] if offset else 0)
        out[name]=forecast(train,test,columns,"residual")+(test[offset] if offset else 0)
    # A non-linear regression baseline with the original predictors.
    def matrix(a):
        return np.column_stack([a[k] for k in FULL])
    model=ExtraTreesRegressor(n_estimators=300,min_samples_leaf=2,random_state=20261218,n_jobs=1)
    out["trees"]=model.fit(matrix(train),train["y"]).predict(matrix(test))
    assert np.isfinite(list(out.values())).all()
    return out


if __name__=="__main__":
    for label in sys.argv[1:] or SIZES:
        train=train_data(label)
        for tag,n in zip(("stories","plays"),COUNTS[label]):
            cols=predict(train,features(label,tag))
            assert np.array_equal(cols["id"],np.arange(n))
            table(f"P_{label}_{tag}.csv",[dict(zip(cols,row)) for row in zip(*cols.values())])
            print(label,tag,n)
