"""Exports every remaining folder of synthetic rows to data/<name>/Txx.parquet or, for replaced variants,
archive/<name>/Txx.parquet (same columns as the five folders of export_synthetic_rows.py).
A collection may have several source folders (unpacked per-generator Parquet files and packed pickles of
the same rows): per table and fit, the first source that holds a generator variant wins, so nothing is doubled."""

import os, sys, pickle, json, glob, re, time
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, zstandard as zs

SRC = os.environ.get("SRC", ".")
OUT = os.environ.get("OUT", "synthetic_rows_export")
TRAIN = os.environ.get("TRAIN", "../train")
COLL = {
    "i": ["rows_i"],
    "e": ["rows_e"],
    "ex": ["rows_ex"],
    "tep": ["rows_tep"],
    "h": ["rows_h"],
    "ho": ["rows_ho", "rows_hop"],
    "m": ["rows_m", "rows_mp"],
    "m2": ["rows_m2", "rows_m2p"],
    "big": ["rows_big"],
    "ctx": ["rows_ctx", "rows_ctxp"],
    "g3": ["rows_g3"],
    "old_g3": ["rows_old_g3"],
    "g3e": ["rows_g3e"],
    "g3f": ["rows_g3f"],
    "g3l": ["rows_g3l"],
    "g3s": ["rows_g3s"],
    "g8b1": ["rows_g8b1"],
    "g8d1": ["rows_g8d1"],
    "zg1_zg2": ["rows_zg1", "rows_zg2", "rows_zp"],
    "zg2_old": ["rows_zg2_old"],
    "zg3_zg4": ["rows_zg3", "rows_zg4", "rows_gp"],
    "zu": ["rows_zu1", "rows_zu2", "rows_zup"],
    "up": ["rows_up"],
    "s5": ["rows_s5"],
    "v1": ["rows_v1"],
    "v4": ["rows_v4"],
    "v7": ["rows_v7"],
    "z4": ["rows_z4"],
    "zz": ["rows_zz"],
    "chp": ["rows_chp"],
    "tk": ["rows_tk"],
}
FORCE = {"g3e": "G3", "g3l": "G3", "g3s": "G3", "g8b1": "G8", "g8d1": "G8"}
if sys.argv[1:]:
    COLL = {k: v for k, v in COLL.items() if k in sys.argv[1:]}
ARCH = {"old_g3", "g3e", "g3l", "g8b1", "g8d1", "zg2_old", "s5", "zu"}
PART = lambda name: "archive" if name in ARCH else "data"
PQ = re.compile(r"^(.*)_(T\d\d)_(f?\d+)\.parquet$")
PK = re.compile(r"^(T\d\d)_(f?\d+)\.pkl$")


def rp(f):
    b = open(f, "rb").read()
    if b[:4] == b"\x28\xb5\x2f\xfd":
        b = zs.ZstdDecompressor().decompress(b, max_output_size=2**32)
    return pickle.loads(b)


def index(folder):
    """{(table, fit): ('pkl', path) or ('pq', {variant: path})}"""
    ix = {}
    for f in os.listdir(f"{SRC}/{folder}"):
        if f.startswith("._"):
            continue
        m = PK.match(f)
        if m:
            ix[(m.group(1), m.group(2))] = ("pkl", f"{SRC}/{folder}/{f}")
            continue
        m = PQ.match(f)
        if m:
            ix.setdefault((m.group(2), m.group(3)), ("pq", {}))[1][m.group(1)] = f"{SRC}/{folder}/{f}"
    return ix


def frames(entry):
    kind, v = entry
    if kind == "pkl":
        d = rp(v)
        return {m: x for m, x in d.items() if hasattr(x, "columns")} if isinstance(d, dict) else {}
    return {m: pd.read_parquet(p) for m, p in v.items()}


summary = {}
for name, folders in COLL.items():
    t0 = time.time()
    idx = [index(f) for f in folders]
    keys = sorted(set().union(*[set(i) for i in idx]), key=lambda x: (x[0], len(x[1]), x[1]))
    S = summary[name] = {"sources": folders, "tables": 0, "fits": 0, "rows": 0, "bytes": 0, "variants": {}, "lost_values": 0, "skipped_columns": set()}
    by_t = {}
    for t, k in keys:
        by_t.setdefault(t, []).append(k)
    for t, ks in by_t.items():
        tr = pd.read_csv(f"{TRAIN}/{t}.csv", nrows=2000)
        feats = [c for c in tr.columns if c not in ("row_id", "label")]
        iscat = {c: tr[c].dtype == object for c in feats}
        schema = pa.schema(
            [("fit", pa.string()), ("generator", pa.string()), ("variant", pa.string())]
            + [(c, pa.string() if iscat[c] else pa.float64()) for c in feats]
            + [("blown", pa.float64())]
        )
        os.makedirs(f"{OUT}/{PART(name)}/{name}", exist_ok=True)
        path = f"{OUT}/{PART(name)}/{name}/{t}.parquet"
        w = None
        nf = 0
        hasblown = False
        tabs = []
        for k in ks:
            got = {}
            for i in idx:
                if (t, k) in i:
                    for m, v in frames(i[(t, k)]).items():
                        got.setdefault(m, v)
            parts = []
            for mech, v in got.items():
                if name in FORCE:
                    mech = f"{FORCE[name]}_{mech}"
                g = re.search(r"G(\d)", mech)
                if g is None or len(v) == 0:
                    continue
                S["skipped_columns"] |= set(map(str, v.columns)) - set(feats) - {"blown"}
                cols = {"fit": np.repeat(k, len(v)), "generator": np.repeat("G" + g.group(1), len(v)), "variant": np.repeat(mech, len(v))}
                for c in feats:
                    if c not in v.columns:
                        cols[c] = np.full(len(v), None, object) if iscat[c] else np.full(len(v), np.nan)
                    elif iscat[c]:
                        s = v[c]
                        cols[c] = s.where(s.isna(), s.astype(str)).astype(object).values
                    else:
                        x = pd.to_numeric(v[c], errors="coerce").astype("float64")
                        S["lost_values"] += int(x.isna().sum() - v[c].isna().sum())
                        cols[c] = x.values
                cols["blown"] = pd.to_numeric(v["blown"], errors="coerce").astype("float64").values if "blown" in v.columns else np.full(len(v), np.nan)
                hasblown |= "blown" in v.columns
                parts.append(pa.table(cols, schema=schema))
                S["variants"][mech] = S["variants"].get(mech, 0) + len(v)
                S["rows"] += len(v)
            if parts:
                tabs.append(pa.concat_tables(parts))
                nf += 1
            if sum(x.nbytes for x in tabs) > 2e8 or (k == ks[-1] and tabs):
                tb = pa.concat_tables(tabs)
                tabs = []
                if w is None:
                    keep = schema if hasblown else schema.remove(schema.get_field_index("blown"))
                    w = pq.ParquetWriter(path, keep, compression="zstd", compression_level=9)
                    keepnames = keep.names
                w.write_table(tb.select(keepnames))
        if w is not None:
            w.close()
            S["tables"] += 1
            S["fits"] += nf
            S["bytes"] += os.path.getsize(path)
    S["skipped_columns"] = sorted(S["skipped_columns"])
    print(name, json.dumps(S), f"{time.time() - t0:.0f}s", flush=True)
json.dump(summary, open(f"{OUT}_summary_extra" + ("_" + "_".join(sys.argv[1:]) if sys.argv[1:] else "") + ".json", "w"), indent=1)
print("DONE")
