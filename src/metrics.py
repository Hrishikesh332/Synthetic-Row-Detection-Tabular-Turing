import numpy as np
import pandas as pd

from .config import GENERATORS, TABLES

PRESENT = 20


def rank_among(values, reference, weight):
    order = np.argsort(reference, kind="mergesort")
    ordered = reference[order]
    mass = np.r_[0.0, np.cumsum(weight[order])]
    below = mass[np.searchsorted(ordered, values, "left")]
    upto = mass[np.searchsorted(ordered, values, "right")]
    return (below + upto) / 2 / mass[-1]


def roc_curve(positive, negative, weight):
    threshold = np.unique(np.r_[positive, negative])[::-1]
    order = np.argsort(negative, kind="mergesort")
    mass = np.r_[0.0, np.cumsum(weight[order])]
    false = 1 - mass[np.searchsorted(negative[order], threshold, "left")] / mass[-1]
    true = 1 - np.searchsorted(np.sort(positive), threshold, "left") / len(positive)
    return np.r_[0.0, false, 1.0], np.r_[0.0, true, 1.0]


def class_weights(test, generator):
    synthetic = 1 - test["p_real"].to_numpy()
    own = synthetic * test[generator].to_numpy()
    return test["p_real"].to_numpy(), own, synthetic - own


def _expected(score, own, negative):
    rank = rank_among(score, score, negative)
    mean = float((rank * own).sum() / own.sum())
    spread = float((rank**2 * own).sum() / own.sum() - mean**2)
    return mean, max(spread, 0.0)


def labelled_pairs(scores, facts):
    rows = []
    for table in TABLES:
        frame = scores[scores["table"] == table]
        test, labelled = frame[frame["part"] == "test"], frame[frame["part"] == "labelled"]
        for generator in sorted(labelled["label"].dropna().unique()):
            positive = labelled[labelled["label"] == generator]
            real, own, other = class_weights(test, generator)
            count = facts[table]["rows_per_generator"][GENERATORS.index(generator)]
            row = {
                "table": table,
                "generator": generator,
                "labelled_rows": len(positive),
                "test_rows": count,
                "detection": rank_among(positive["synthetic"].to_numpy(), test["synthetic"].to_numpy(), real).mean(),
                "attribution": rank_among(positive[generator].to_numpy(), test[generator].to_numpy(), other).mean(),
            }
            if count >= PRESENT:
                for task, column, negative in (("detection", "synthetic", real), ("attribution", generator, other)):
                    mean, spread = _expected(test[column].to_numpy(), own, negative)
                    row[f"{task}_expected"] = mean
                    row[f"{task}_error"] = np.sqrt(spread / len(positive))
            rows.append(row)
    return pd.DataFrame(rows)


def expected_loss(scores, facts):
    rows = []
    for table in TABLES:
        test = scores[(scores["table"] == table) & (scores["part"] == "test")]
        for index, generator in enumerate(GENERATORS):
            count = facts[table]["rows_per_generator"][index]
            if count < PRESENT:
                continue
            real, own, other = class_weights(test, generator)
            detection, _ = _expected(test["synthetic"].to_numpy(), own, real)
            attribution, _ = _expected(test[generator].to_numpy(), own, other)
            rows.append(
                {
                    "table": table,
                    "generator": generator,
                    "test_rows": count,
                    "detection": detection,
                    "attribution": attribution,
                }
            )
    loss = pd.DataFrame(rows)
    loss["score"] = (loss["detection"] + loss["attribution"]) / 2
    loss["lost"] = (1 - loss["score"]) / len(loss)
    return loss


def confusion(scores, facts):
    labelled = scores[scores["part"] == "labelled"]
    count = [facts[t]["rows_per_generator"][GENERATORS.index(g)] for t, g in zip(labelled["table"], labelled["label"])]
    labelled = labelled[np.array(count) >= PRESENT]
    synthetic = 1 - labelled["p_real"].to_numpy()
    shares = pd.DataFrame(labelled[GENERATORS].to_numpy() * synthetic[:, None], columns=GENERATORS)
    shares.insert(0, "real", labelled["p_real"].to_numpy())
    return shares.groupby(labelled["label"].to_numpy()).mean().reindex(GENERATORS)


def pooled_curves(scores):
    curves = {}
    labelled = scores[scores["part"] == "labelled"]
    for generator in GENERATORS:
        parts = {"detection": [[], [], []], "attribution": [[], [], []]}
        for table in labelled.loc[labelled["label"] == generator, "table"].unique():
            frame = scores[scores["table"] == table]
            test = frame[frame["part"] == "test"]
            positive = frame[(frame["part"] == "labelled") & (frame["label"] == generator)]
            real, _, other = class_weights(test, generator)
            for task, column, negative in (("detection", "synthetic", real), ("attribution", generator, other)):
                rank = rank_among(test[column].to_numpy(), test[column].to_numpy(), negative)
                parts[task][0].append(rank_among(positive[column].to_numpy(), test[column].to_numpy(), negative))
                parts[task][1].append(rank)
                parts[task][2].append(negative / negative.sum())
        curves[generator] = {
            task: roc_curve(np.concatenate(p), np.concatenate(n), np.concatenate(w)) for task, (p, n, w) in parts.items()
        }
    return curves


def auc(curve):
    false, true = curve
    return float(np.trapz(true, false))
