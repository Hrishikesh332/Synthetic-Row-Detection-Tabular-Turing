"""Stage C: combine the stage A scores with the copy posterior of stage B into the submission file.

Per table, with rank(.) the within-table rank:
  synthetic  rank blend of the stage A detectors and 1 - P(real) of the copy posterior, mapped through a sigmoid and
             combined by a probabilistic OR with the supervised detectors of the table's labelled generators;
             rows the copies call a blown-up G6 sample get the top score.
  G1 .. G9   unlabelled generator: 0.9 copy posterior + 0.1 stage A posterior (cross-table and refined), mixed with the
             table-adapted LDA where the table has labels, and excluded where a labelled generator claims the row;
             labelled generator: the supervised in-table model with the stage A posteriors.
"""

import numpy as np
import pandas as pd

from .config import ALL_TABLES, DATA, GENS, POSTERIOR, REFERENCE, SUBMISSIONS, TABLES

SPLITS = ("0", "0f", "1", "1f")
DET_W = (0.6, 0.1, 0.3)
DET_NEW = 0.5
GAMMA = 0.5
WQ = 0.9
OWN_W = 0.1
LAB_W = (0.5, 0.35, 0.15)


def load_posterior(splits=SPLITS):
    """Copy posterior of every pool row, averaged over the four A/B fits."""
    fits = [
        pd.concat([pd.read_pickle(POSTERIOR / f"{t}_{s}.pkl") for t in TABLES], ignore_index=True)
        for s in splits
    ]
    fits = [z.fillna({c: 0.0 for c in z if c.startswith("zp_")}) for z in fits]
    cols = [c for c in fits[0] if c.startswith("zp_")]
    Z = fits[0].copy()
    Z[cols] = np.mean([z[cols].values for z in fits], 0)
    return Z, cols


def copy_scores(Z, cols, eps=1e-3):
    """Log posterior over G1..G9 (mean over each generator's copies, renormalised) and P(real), by row_id."""
    P = Z[cols].values
    D = np.column_stack(
        [P[:, [i for i, c in enumerate(cols) if c.startswith("zp_" + g + "_")]].mean(1) for g in GENS]
    )
    D = D / D.sum(1, keepdims=True)
    columns = ["n_" + g for g in GENS] + ["n_real"]
    return pd.DataFrame(np.c_[np.log(D + eps), Z.zp_real.values], columns=columns, index=Z.row_id.values)


def table_scores(d, n):
    """Final scores of one table's pool rows. d: stage A output, n: copy scores aligned with d."""
    rank = lambda x: pd.Series(np.asarray(x, float)).rank(pct=True).values
    labelled = [c[4:] for c in d if c.startswith("sup_") and d[c].notna().any()]
    assert d.loc[d.part == "L", "known"].all() and set(labelled) == set(d.label[d.part == "L"])
    has_own = len(labelled) > 0 and "qown_G1" in d

    r_a = DET_W[0] * rank(d.det_glob) + DET_W[1] * rank(d.det_pu) + DET_W[2] * rank(d.det_st)
    r = rank((1 - DET_NEW) * rank(r_a) + DET_NEW * rank(-n.n_real))
    keep = 1 - 1 / (1 + np.exp(-(r - 0.7) / 0.06))
    for g in labelled:
        keep = keep * (1 - np.clip(d["sup_" + g].values, 0, 1) ** GAMMA)
    out = pd.DataFrame(
        {"row_id": d.row_id.values, "part": d.part.values, "synthetic": (1 - keep) * 0.98 + 0.02 * r}
    )

    for g in GENS:
        stage_a = 0.5 * rank(d["q0_" + g]) + 0.5 * rank(d["q1_" + g])
        if g in labelled:
            out[g] = LAB_W[0] * rank(d["asupz_" + g]) + LAB_W[1] * stage_a + LAB_W[2] * rank(d["qown_" + g])
            continue
        q = WQ * rank(n["n_" + g]) + (1 - WQ) * stage_a
        q_own = rank(d["qown_" + g]) if has_own else q
        x = (1 - OWN_W) * q + OWN_W * q_own
        for h in labelled:
            x = x * (1 - np.clip(d["asupz_" + h].values, 0, 1))
        out[g] = x
    return out


def main():
    R = pd.read_pickle(REFERENCE / "in_table.pkl")
    Z, cols = load_posterior()
    N = copy_scores(Z, cols)
    S = pd.concat(
        [table_scores(d, N.loc[d.row_id.values]) for _, d in R.groupby("table", sort=False)],
        ignore_index=True,
    )
    blown = Z.set_index("row_id").zp_G6_bl.reindex(S.row_id.values).fillna(0).values
    S["synthetic"] = np.where(blown > 0.5, np.maximum(S.synthetic, 0.98 + 0.02 * blown), S.synthetic)

    sample = pd.read_csv(DATA / "sample_submission.csv")
    S = S[S.part == "test"]
    sub = sample[["row_id"]].merge(
        S[["row_id", "synthetic"] + GENS], on="row_id", how="left", validate="one_to_one"
    )
    if set(TABLES) != set(ALL_TABLES):
        sub[["synthetic"] + GENS] = sub[["synthetic"] + GENS].fillna(0.5)
    sub[["synthetic"] + GENS] = sub[["synthetic"] + GENS].clip(0, 1).round(6)
    assert list(sub.columns) == list(sample.columns) and np.isfinite(sub.iloc[:, 1:].values).all()
    SUBMISSIONS.mkdir(parents=True, exist_ok=True)
    sub.to_csv(SUBMISSIONS / "submission.csv", index=False)
    print(len(sub), "rows written to", SUBMISSIONS / "submission.csv")


if __name__ == "__main__":
    main()
