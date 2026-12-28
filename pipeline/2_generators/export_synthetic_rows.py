"""Converts the stored synthetic rows (one compressed pickle per table and fit, {mechanism: frame})
into one Parquet file per collection and table: columns fit, generator, variant, then the features."""

import os, sys, pickle, json, glob, re, time
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, zstandard as zs

SRC = os.environ.get("SRC", ".")
OUT = os.environ.get("OUT", "synthetic_rows_export")
TRAIN = os.environ.get("TRAIN", "../train")
COLL = {
    "main": "rows_tp",
    "g1_rank_noise": "rows_tg",
    "g2_corrected_split": "rows_tb",
    "g8_five_critic_steps": "rows_th",
    "early": "rows_kp",
    "holdout": "rows_ho",
}
only = sys.argv[1:]


def rp(f):
    b = open(f, "rb").read()
    if b[:4] == b"\x28\xb5\x2f\xfd":
        b = zs.ZstdDecompressor().decompress(b, max_output_size=2**32)
    return pickle.loads(b)


def gen_of(mech):
    m = re.search(r"G(\d)", mech)
    return "G" + m.group(1)


summary = {}
for name, folder in COLL.items():
    if only and name not in only:
        continue
    files = sorted(f for f in glob.glob(f"{SRC}/{folder}/T*_*.pkl") if "/._" not in f)
    by_t = {}
    for f in files:
        t, k = os.path.basename(f)[:-4].split("_", 1)
        by_t.setdefault(t, []).append((k, f))
    os.makedirs(f"{OUT}/data/{name}", exist_ok=True)
    S = summary[name] = {"tables": 0, "fits": 0, "rows": 0, "bytes": 0, "variants": {}, "extra": set(), "fitnums": []}
    t0 = time.time()
    for t in sorted(by_t):
        tr = pd.read_csv(f"{TRAIN}/{t}.csv", nrows=2000)
        feats = [c for c in tr.columns if c not in ("row_id", "label")]
        iscat = {c: tr[c].dtype == object for c in feats}
        first = rp(by_t[t][0][1])
        if not isinstance(first, dict):
            print("skip (not a dict)", name, t)
            continue
        extra = sorted({c for v in first.values() if hasattr(v, "columns") for c in v.columns} - set(feats))
        fields = [("fit", pa.string()), ("generator", pa.string()), ("variant", pa.string())]
        fields += [(c, pa.string() if iscat[c] else pa.float64()) for c in feats] + [(c, pa.float64()) for c in extra]
        schema = pa.schema(fields)
        w = pq.ParquetWriter(f"{OUT}/data/{name}/{t}.parquet", schema, compression="zstd", compression_level=9)
        nf = 0
        for k, f in sorted(by_t[t], key=lambda x: (len(x[0]), x[0])):
            d = first if f == by_t[t][0][1] else rp(f)
            parts = []
            for mech, v in d.items():
                if not hasattr(v, "columns") or len(v) == 0:
                    continue
                unknown = set(v.columns) - set(feats) - set(extra)
                S["extra"] |= unknown | set(extra)
                cols = {"fit": np.repeat(k, len(v)), "generator": np.repeat(gen_of(mech), len(v)), "variant": np.repeat(mech, len(v))}
                for c in feats:
                    if c not in v.columns:
                        cols[c] = np.full(len(v), None, object) if iscat[c] else np.full(len(v), np.nan)
                    elif iscat[c]:
                        s = v[c]
                        cols[c] = s.where(s.isna(), s.astype(str)).astype(object).values
                    else:
                        cols[c] = pd.to_numeric(v[c], errors="coerce").astype("float64").values
                for c in extra:
                    cols[c] = pd.to_numeric(v[c], errors="coerce").astype("float64").values if c in v.columns else np.full(len(v), np.nan)
                parts.append(pa.table(cols, schema=schema))
                S["variants"][mech] = S["variants"].get(mech, 0) + len(v)
                S["rows"] += len(v)
            if parts:
                w.write_table(pa.concat_tables(parts))
                nf += 1
                m = re.search(r"(\d+)$", k)
                if m:
                    S["fitnums"].append(int(m.group(1)))
        w.close()
        S["tables"] += 1
        S["fits"] += nf
        S["bytes"] += os.path.getsize(f"{OUT}/data/{name}/{t}.parquet")
    S["extra"] = sorted(S["extra"])
    fn = sorted(set(S["fitnums"]))
    S["fit_range"] = [fn[0], fn[-1]] if fn else None
    S["pool_fits_220_299"] = sum(220 <= x <= 299 for x in S["fitnums"])
    del S["fitnums"]
    print(name, json.dumps(S), f"{time.time() - t0:.0f}s", flush=True)
json.dump(summary, open(f"{OUT}_summary_{'_'.join(only) or 'all'}.json", "w"), indent=1)
