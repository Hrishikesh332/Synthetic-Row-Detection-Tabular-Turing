"""Which generators are in a table's test rows, and how many rows of each? Posteriors are calibrated on out-of-sample copies and held-out real rows (temperature and one offset per class), then the composition of the
unlabelled test rows is estimated by EM with a sparse prior. Scores for the metric: synthetic = sum over the present generators of p(x|g)/p(x|real); column g = p(x|g) / sum of the others weighted by their numbers.
Test rows are used without any labels."""

import os, sys, numpy as np, pandas as pd
from scipy.optimize import minimize

GEN = [f'G{i}' for i in range(1, 10)]


def ten(P, CL):
    """n x 10 log posterior (real, G1..G9), both kinds of G6 together"""
    P = np.asarray(P, float)
    return np.log(
        np.column_stack(
            [P[:, CL.index('real')]]
            + [P[:, CL.index(g)] + (P[:, CL.index('G6b')] if g == 'G6' else 0) for g in GEN]
        ).clip(1e-6)
    )


def fit_cal(LP, y, w, lam=0.02):
    """log p(c|x) = T log P_c + b_c, weighted likelihood with equal class weights, shrunk to T=1, b=0. Returns (T, b)"""
    present = np.unique(y)
    W = w / w.sum()

    def f(v):
        T = np.exp(v[0])
        b = v[1:]
        Z = T * LP + b
        m = Z.max(1, keepdims=True)
        E = np.exp(Z - m)
        S = E.sum(1, keepdims=True)
        R = E / S
        l = -(W * (Z[np.arange(len(y)), y] - m[:, 0] - np.log(S[:, 0]))).sum()
        G = R.copy()
        G[np.arange(len(y)), y] -= 1
        G *= W[:, None]
        return (
            l + lam * (b @ b) / 10 + lam * v[0] ** 2,
            np.r_[(G * LP).sum() * T + 2 * lam * v[0], G.sum(0) + 2 * lam * b / 10],
        )

    r = minimize(f, np.zeros(11), jac=True, method='L-BFGS-B')
    return np.exp(r.x[0]), r.x[1:]


def apply_cal(LP, c):
    Z = c[0] * LP + c[1]
    Z = Z - Z.max(1, keepdims=True)
    return Z - np.log(np.exp(Z).sum(1, keepdims=True))


def em(LR, n0=None, real=None, kappa=0.0, alpha=1.0, it=500, start=None):
    """composition by EM. LR: n x 10 log likelihoods (any common row offset). real/kappa: beta-like prior on the real share (mean, strength in rows); alpha<1: sparse Dirichlet on the generators"""
    E = np.exp(LR - LR.max(1, keepdims=True))
    n = len(E)
    p = np.r_[0.78, np.full(9, 0.22 / 9)] if start is None else start.copy()
    for _ in range(it):
        R = E * p
        R /= R.sum(1, keepdims=True)
        c = R.sum(0)
        if kappa:
            c[0] += kappa * real
            c[1:] += kappa * (1 - real) * c[1:].sum() ** -1 * c[1:] if c[1:].sum() > 0 else 0
        c[1:] = np.maximum(c[1:] + alpha - 1, 1e-9)
        q = c / c.sum()
        if np.abs(q - p).max() < 1e-7:
            p = q
            break
        p = q
    return p, float(np.log((E * p).sum(1)).sum())


def presence(LR, real=0.78, kappa=200.0, floor=30, pin=0.7, sweeps=3):
    """subset of present generators by greedy search on the penalised likelihood: every present generator has at least `floor` rows. Returns shares, probability of presence per generator"""
    n = len(LR)
    E = np.exp(LR - LR.max(1, keepdims=True))
    lo = min(floor, 0.25 * 0.22 * n) / n

    def fit(S):
        p = np.zeros(10)
        p[0] = real
        p[1:][S] = (1 - real) / max(S.sum(), 1)
        if not S.any():
            p[0] = 1
        for _ in range(60):
            R = E * p
            R /= R.sum(1, keepdims=True)
            c = R.sum(0)
            s = c[0] + kappa * real
            tot = n + kappa
            q = c.copy()
            q[0] = s / tot
            q[1:] = c[1:] / max(c[1:].sum(), 1e-9) * (1 - q[0])
            sm = S & (q[1:] < lo)
            if sm.any():
                big = S & ~sm
                rest = 1 - q[0] - lo * sm.sum()
                q[1:][sm] = lo
                q[1:][big] = (
                    q[1:][big] / max(q[1:][big].sum(), 1e-9) * max(rest, 1e-6) if big.any() else q[1:][big]
                )
                q /= q.sum()
            if np.abs(q - p).max() < 1e-6:
                break
            p = q
        a, b = kappa * real, kappa * (1 - real)
        return p, np.log((E * p).sum(1) + 1e-300).sum() + a * np.log(p[0]) + b * np.log(
            max(1 - p[0], 1e-9)
        ) + S.sum() * np.log(pin) + (9 - S.sum()) * np.log(1 - pin)

    S = np.ones(9, bool)
    p, l = fit(S)
    d = np.zeros(9)
    for s in range(sweeps):
        ch = False
        for i in range(9):
            S2 = S.copy()
            S2[i] = ~S2[i]
            if not S2.any():
                continue
            p2, l2 = fit(S2)
            d[i] = (l - l2) if S[i] else (l2 - l)
            if l2 > l:
                S, p, l = S2, p2, l2
                ch = True
        if not ch:
            break
    return p, 1 / (1 + np.exp(-d.clip(-30, 30))), S


def scores(LR, p, pp, eps=0.03):
    """synthetic score and nine attribution scores. pp: probability of presence"""
    L = LR - LR[:, :1]
    w = np.maximum(pp, eps)
    syn = np.log((np.exp(L[:, 1:].clip(-40, 40)) * w).sum(1))
    pi = np.maximum(p[1:], eps * 0.22 / 9)
    A = []
    M = LR - LR.max(1, keepdims=True)
    E = np.exp(M[:, 1:]) + 1e-300
    for j in range(9):
        o = [i for i in range(9) if i != j]
        A.append(np.log(E[:, j]) - np.log((E[:, o] * pi[o]).sum(1)))
    return syn, np.stack(A, 1)
