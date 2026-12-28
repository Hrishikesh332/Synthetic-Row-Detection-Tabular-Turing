import json

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp

from .config import FINAL, GENERATORS, RESULTS, TABLES

SCORES = RESULTS / "final_scores.parquet"
FACTS = RESULTS / "table_facts.json"


def export_scores(code, submission, name=FINAL):
    final = pd.read_pickle(code / "out" / f"build21_{name}.pkl")
    frames = []
    for table in TABLES:
        index, evidence, share, _, detection, attribution, _ = final[table]
        posterior = evidence + np.log(share)
        frame = pd.DataFrame(expit(np.clip(attribution, -40, 40)), columns=GENERATORS)
        frame.insert(0, "synthetic", expit(np.clip(detection, -40, 40)))
        frame.insert(0, "p_real", np.exp(posterior[:, 0] - logsumexp(posterior, axis=1)))
        frame.insert(0, "row_id", index.get_level_values(1).to_numpy())
        frame.insert(0, "part", np.where(index.get_level_values(0) == "test", "test", "labelled"))
        frame.insert(0, "table", table)
        frames.append(frame)
    scores = pd.concat(frames, ignore_index=True)
    scores[["synthetic"] + GENERATORS] = scores[["synthetic"] + GENERATORS].clip(0, 1).round(9)
    written = pd.read_csv(submission).set_index("row_id")
    test = scores["part"] == "test"
    assert np.allclose(scores.loc[test, written.columns], written.loc[scores.loc[test, "row_id"]], atol=1e-9)
    scores.loc[test, written.columns] = written.loc[scores.loc[test, "row_id"]].to_numpy()
    return scores


def export_facts(code, data, mix):
    composition = pd.read_pickle(code / "out" / f"compo3_{mix}.pkl")
    sizes = pd.read_pickle(code / "out" / "ntab27.pkl")
    facts = {}
    for table in TABLES:
        train = pd.read_csv(data / "train" / f"{table}.csv", usecols=["label"])
        entry = composition[table]
        candidates, _, weight = sizes[table]
        original = int(candidates[int(np.argmax(weight))]) if np.max(weight) > 0.5 else None
        facts[table] = {
            "released_real_rows": int((train["label"] == "real").sum()),
            "labelled_synthetic_rows": int((train["label"] != "real").sum()),
            "test_rows": int(len(pd.read_csv(data / "test" / f"{table}.csv", usecols=["row_id"]))),
            "original_real_rows": original,
            "hidden_fit_rows": original // 4 if original else None,
            "synthetic_test_rows": float(entry["S"]),
            "rows_per_generator": [round(float(x), 1) for x in entry["n"]],
        }
    return facts


def save(scores, facts):
    RESULTS.mkdir(exist_ok=True)
    scores.to_parquet(SCORES, index=False)
    FACTS.write_text(json.dumps(facts, indent=1))


def load_facts():
    return json.loads(FACTS.read_text())


def load_scores(data):
    scores = pd.read_parquet(SCORES)
    labels = pd.concat(
        pd.read_csv(data / "train" / f"{table}.csv", usecols=["row_id", "label"]) for table in TABLES
    )
    labels = labels[labels["label"] != "real"].set_index("row_id")["label"]
    scores["label"] = scores["row_id"].map(labels).where(scores["part"] == "labelled")
    return scores


def submission(scores, data):
    order = pd.read_csv(data / "sample_submission.csv", usecols=["row_id"])
    test = scores.loc[scores["part"] == "test", ["row_id", "synthetic"] + GENERATORS]
    merged = order.merge(test, on="row_id", how="left", validate="one_to_one")
    assert len(merged) == len(order) and merged.notna().all().all()
    return merged
