import numpy as np
import pandas as pd

RULES = {"T36": {"count": "f10", "spread": "f01", "decimals": 2}, "T23": {"count": "f04", "spread": "f10", "decimals": 3}}
_CACHE = {}


def grid(real, rule):
    counts = np.sort(real[rule["count"]].unique())
    count_step = np.median(np.diff(counts)[:8])
    values = np.sort(real[rule["spread"]].unique())
    gaps = np.diff(values)
    step = gaps[gaps > 1e-6].min()
    for limit in (60, 200, 700, 2500, 8000, 30000, 10**7):
        for _ in range(3):
            code = np.round((values - values[0]) / step)
            near = (code > 0) & (code <= limit)
            step = ((values - values[0])[near] * code[near]).sum() / (code[near] ** 2).sum()
    return counts[0], count_step, values[0], step


def decode(rows, rule, scale):
    count = np.rint((rows[rule["count"]].to_numpy() - scale[0]) / scale[1]).astype(int)
    spread = np.rint((rows[rule["spread"]].to_numpy(float) - scale[2]) / scale[3]).astype(int)
    return np.maximum(count, 0), np.maximum(spread, 0)


def _sums_of_squares(count, limit, largest):
    steps = np.arange(limit + 1)
    if count == 3:
        x, y = np.meshgrid(steps, steps)
        return np.unique(3 * (x**2 + y**2) - (x + y) ** 2)
    found = set()
    for z in range(limit + 1):
        x, y = np.meshgrid(steps[z:], steps[z:])
        q = 4 * (x**2 + y**2 + z * z) - (x + y + z) ** 2
        found.update(np.unique(q[q <= largest]).tolist())
    return np.array(sorted(found))


def attainable(count, decimals, largest):
    key = (count, decimals, largest)
    if key in _CACHE:
        return _CACHE[key]
    unit = 10**decimals
    possible = np.zeros(largest + 1, bool)
    possible[0] = True
    if count == 2:
        gap = np.arange(int(largest / unit * 1.5) + 3)
        value = np.rint(gap / np.sqrt(2) * unit).astype(int)
    else:
        top = int(count * (count - 1) * (largest / unit + 1) ** 2) + 2
        if count <= 4:
            limit = min(int(np.sqrt(2 * count) * largest / unit) + 3, 400 if count == 3 else 160)
            squares = _sums_of_squares(count, limit, top)
        else:
            q = np.arange(top + 1)
            r = np.arange(count)
            squares = q[np.isin(q % (2 * count), np.unique((count * r - r * r) % (2 * count)))]
        value = np.rint(np.sqrt(squares / (count * (count - 1))) * unit).astype(int)
    possible[value[value <= largest]] = True
    _CACHE[key] = possible
    return possible


def check(count, spread, decimals, largest):
    fits = np.zeros(len(count), bool)
    chance = np.ones(len(count))
    spread = np.minimum(spread, largest)
    for value in np.unique(count):
        rows = np.where(count == value)[0]
        table = attainable(int(value), decimals, largest)
        total = np.r_[0, np.cumsum(table)]
        s = spread[rows]
        window = np.maximum((s * 0.15).astype(int), 10**decimals // 4)
        low = np.maximum(s - window, 1)
        high = np.maximum(np.minimum(s + window, largest), low)
        fits[rows] = table[s]
        chance[rows] = (total[high + 1] - total[low]) / (high + 1 - low)
    return fits, chance


def consistency(data, smallest=2, largest_count=8):
    rows = []
    for table, rule in RULES.items():
        train = pd.read_csv(data / "train" / f"{table}.csv")
        scale = grid(train[train["label"] == "real"], rule)
        count, spread = decode(train, rule, scale)
        limit = int(spread.max() * 1.6) + 500
        use = (count >= smallest) & (count <= largest_count) & (spread > 0)
        fits, chance = check(count[use], spread[use], rule["decimals"], limit)
        labels = train.loc[use, "label"].to_numpy()
        for label in ["real"] + sorted(set(labels) - {"real"}):
            mask = labels == label
            rows.append(
                {
                    "table": table,
                    "label": label,
                    "rows": int(mask.sum()),
                    "consistent": float(fits[mask].mean()),
                    "chance": float(chance[mask].mean()),
                }
            )
    return pd.DataFrame(rows)
