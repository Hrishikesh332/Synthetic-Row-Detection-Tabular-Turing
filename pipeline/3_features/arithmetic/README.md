# Arithmetic

Hidden arithmetic of the number columns, one rule module per table.

| File | Purpose |
|---|---|
| `arif.py` | Arithmetic of summary columns (group ari), T36 and T23: one column is a count n, another the standard deviation s of whole numbers -> for a small … |
| `arith01.py` | T01: a row = n list entries (n = f16 + 5) with three hidden lists (quantity, price, amount). |
| `arith03.py` | T03, T13, T16 (same data set): the number columns are summary statistics of a hidden series of n readings x_1..x_n, every x a multiple of 0.1, at … |
| `arith04.py` | T04: every row describes a hidden list of n items with x (0.01), y (0.001, nearly the same for all items of a row), r = 60*y/x and a starting time.  … |
| `arith05.py` | T05 (and T11 through arith11.py): a row = a hidden list of N entries, each with a size (whole number) and a time (minutes). |
| `arith06.py` | T06: f09 = mean (2 decimals) and f05 = standard deviation (2 decimals) of an unknown number n of whole numbers >= 0. |
| `arith06v.py` | T06, new version (r11): all columns of arith06.py plus w_* and r_*. |
| `arith07.py` | T07: number columns = whole-number summaries of a hidden list of f09 + 191 days: f08 = number of days of one kind (all of them in 84 % of the … |
| `arith08.py` | T08: a hidden whole number n (number of items behind a row) ties f02, f04, f03, f07 and f09 together: f02 = a sum with c items that carry a huge … |
| `arith09.py` | T09: all 16 number columns are summaries of one hidden list of n events; event i has a day, a whole number x >= 0 and one of at most 10 categories; n … |
| `arith10.py` | T10: every row describes a hidden list of n amounts (sorted z1 <= .. <= zn, mostly whole numbers) and the n - 1 whole distances (days) between them; … |
| `arith11.py` | T11: same hidden list as T05 (sizes f18 smallest, f11 third largest, f16 second largest, f19 90 % quantile, f20 largest; f12 total; gaps: f22 … |
| `arith12.py` | T12: a row = n list entries (n = f28 + 4) with three hidden lists: quantity (whole numbers), price (whole cents), amount (whole cents). |
| `arith13.py` | T13 (same data set as T03 and T16, see arith03.py): n hidden readings that are multiples of 0.1.  f10 = standard error, f03 = SD (4 decimals), f05 = … |
| `arith14.py` | T14: all columns of arith14.py unchanged, new ones for a third hidden series Z of the same N items (the first column = b_all, the evidence of all … |
| `arith15.py` | T15: no exact arithmetic between the columns, but regularities that belong to the row: f17 + 1 and f20 + 1 (raw units) are multiples of five in 92 % … |
| `arith16.py` | T16 (same data set as T03 and T13, see arith03.py): n hidden readings that are multiples of 0.1.  f03 = standard error, f07 = SD, f01 = excess … |
| `arith17.py` | T17: four number columns are summaries of the same hidden series of n items; n is in no column (7 .. about 2,300, median 190), but it follows from … |
| `arith17v.py` | T17 (and the rows of T09 written as rows of T17): the columns of arith17.py plus two links between f02, f09 and the hidden list of n items, found 27 … |
| `arith18.py` | T18 (same data set as T02 and T10): every row describes a hidden list of n = f27 + 4 items; the number columns are summaries of several numbers of … |
| `arith19.py` | T19: the number columns are summaries of a hidden list of n whole numbers x >= 1 in two versions (a: some numbers smaller than in b, sum Ta <= Tb), … |
| `arith20.py` | T20 (and, through this library, T28 and T19-like tables): the number columns are summaries of a hidden list of n whole numbers (n in f08), in two … |
| `arith21.py` | T21 (library for T26 and T31): the number columns are summaries of n hidden items (n = f03 + 8). |
| `arith22.py` | T22: f05 = a/n and f08 = 2c/n (both rounded to 5 decimals) with whole numbers a, c and the SAME hidden whole number n, and n is slightly below the … |
| `arith23.py` | T23 (and T36 through arith36): f04 (f10) = count n, f10 (f01) = standard deviation s of n whole numbers.  Columns of the built-in part of arif.py … |
| `arith23v.py` | T23 (and T36 through arith36v), new version (r11): all columns of arith23.py plus v_*. |
| `arith24.py` | T24 (same data set as T09 and T17): the number columns are summaries of a hidden list of n items; n is in no column, but n = N - d with N = f06 + 8 … |
| `arith25.py` | T25: ten number columns are summaries of one hidden table of days x 96 quarter-hour values (whole numbers >= 0): f01 largest daily total, f06 mean … |
| `arith26.py` | T26 (same kind of table as T21, library in arith21.py, arith31.py): the number columns are summaries of n hidden items, n itself is NOT listed but … |
| `arith27.py` | T27: every row summarises n = k03 + 8 hidden events of one group (the same kind of events as in T30): duration T_i (whole seconds), amount A_i … |
| `arith27v.py` | T27, second version: all columns of arith27.py and new ones that compare a row with its possible partner rows in the related tables T30 and T04. |
| `arith28.py` | T28: summaries of a hidden list of n whole numbers, two versions of the list (library and explanation in arith20.py). |
| `arith29.py` | T29: every row describes a hidden series of n = 178 .. 212 values (n is in no column). |
| `arith30.py` | T30: every row summarises n = f10 + 4 hidden events that all have the same amount A = 600 (f02 + .455).  Event i has the value y_i (unit .01) and the … |
| `arith30v.py` | T30, second version: all columns of arith30.py and new ones that compare a row with its possible partner rows in the related tables T04 and T27 (same … |
| `arith31.py` | T31 (same kind of table as T21, library in arith21.py): the number columns are summaries of n hidden items (n = f10 + 7). |
| `arith32.py` | T32: a hidden whole number m (8 .. 392, number of items behind a row) ties f02, f05, f06, f17, f10 and f11 together. |
| `arith33.py` | T33: every row summarises n hidden sales lines (quantity q whole, price p with 2 decimals, revenue q * p, date and time).  In whole steps above the … |
| `arith34.py` | T34: the number columns are statistics of ONE hidden list of V events (year, whole number x >= 1): V = f02, N = sum x = f09, f15 = sample sd of x, … |
| `arith35.py` | T35: a row = n items (n = f14 + 8) of k groups (k hidden, 2 <= k <= n); the number columns summarise hidden lists of whole numbers. |
| `arith36.py` | T36: count f10, standard deviation f01; same rule and columns as T23, see arith23.py |
| `arith37.py` | T37: f18 and f20 are the two parts of a hidden total M = f18 + f20 (raw units) that is mostly a whole number: 78 % of the released real rows (26 % … |
| `arith38.py` | T38: f05 = smallest, f04 = a mean, f09 = largest and f12 = total of a hidden list of whole numbers, all four on the same whole-number scale (raw … |
| `basefeat.sh` | base feature groups for simulated fits whose rows are in rows_tp (same steps as macfit.sh without the simulation), then the arithmetic features |
| `donor.py` | Donor counts: a copied value still carries the hidden count n of the row it was copied from. |
| `floors.py` | safety weight of absent generators in the final formula (mix3.py, FLD detection, FLA attribution): expected score under the posterior with the count … |
| `night.sh` | new simulated fits on the Mac with every feature group (macfit.sh: rows of G1 with the corrected mechanism, G2-G8, features; then the arithmetic … |
| `research/r1/lib.py` |  |
| `research/r1/sdlib.py` | T36 / T23: one column is a count n, another the standard deviation s of n numbers.  When the numbers are whole, n(n-1)s^2 is a whole number of a … |
| `twinlib.py` | Rows that T23, T36 and T06 share (cut from the same data set, see sibf.py): the count n of T23 / T36 against the SUM X of T06.  A row of one table … |
