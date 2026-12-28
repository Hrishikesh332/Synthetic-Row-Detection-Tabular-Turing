"""Restores the stored copies of the generators from the published Parquet files, so that the fits need not be
regenerated:   python out/rows_from_parquet.py DATADIR [TABLES] [check]

DATADIR = the folder `data` of the data set (one folder per collection, one Parquet file per table, columns
fit, generator, variant, then the columns of the table). Written here: rows_tp, rows_kp, rows_tg, rows_tb, rows_th,
one file {table}_{fit}.pkl = {variant: frame} each, the form in which k_tpu.py, k_rows.py and night.sh leave them.
With `check` nothing is written: every restored frame is compared with the file that is already there.
The export is out/export_synthetic_rows.py."""

import os, sys, pickle
import numpy as np, pandas as pd, pyarrow.parquet as pq

MAP = {"main": "rows_tp", "early": "rows_kp", "g1_rank_noise": "rows_tg", "g2_corrected_split": "rows_tb", "g8_five_critic_steps": "rows_th"}
src = sys.argv[1]
tabs = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] != "check" else None
check = sys.argv[-1] == "check"


def load(f):
    b = open(f, "rb").read()
    if b[:4] == b"\x28\xb5\x2f\xfd":
        import zstandard

        b = zstandard.ZstdDecompressor().decompress(b, max_output_size=2**32)
    return pickle.loads(b)


n = bad = 0
for coll, out in MAP.items():
    if not os.path.isdir(f"{src}/{coll}"):
        continue
    os.makedirs(out, exist_ok=True)
    for name in sorted(os.listdir(f"{src}/{coll}")):
        t = name[:-8]
        if not name.endswith(".parquet") or (tabs and t not in tabs):
            continue
        pf = pq.ParquetFile(f"{src}/{coll}/{name}")
        for g in range(pf.num_row_groups):
            df = pf.read_row_group(g).to_pandas()
            for k, part in df.groupby("fit", sort=False):
                d = {}
                for v, x in part.groupby("variant", sort=False):
                    x = x.drop(columns=["fit", "generator", "variant"]).reset_index(drop=True)
                    if "blown" in x.columns:
                        x = x.drop(columns="blown") if x["blown"].isna().all() else x.assign(blown=x["blown"].astype(bool))
                    d[v] = x
                f = f"{out}/{t}_{k}.pkl"
                n += 1
                if check:
                    o = load(f)
                    try:
                        assert list(o) == list(d)
                        for v in d:
                            pd.testing.assert_frame_equal(o[v].reset_index(drop=True), d[v], check_exact=True)
                    except AssertionError as e:
                        bad += 1
                        print("differs", f, str(e)[:200])
                else:
                    pickle.dump(d, open(f + ".tmp", "wb"), protocol=4)
                    os.replace(f + ".tmp", f)
print(("checked" if check else "written"), n, "files" + (f", {bad} differ" if check else ""))
