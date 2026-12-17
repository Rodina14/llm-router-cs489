import re
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def is_mc(q):
    return bool(
        re.search(r"\bA\)\s", q)
        and re.search(r"\bD\)\s", q)
    )


class HandFeatures(BaseEstimator, TransformerMixin):

    CUES = r"\b(how many|how much|calculate|total|each|per|more than|less than|fewer|twice|half|times)\b"

    def _f(self, X):
        rows = []

        for q in X:
            rows.append([
                np.log1p(len(q)),
                np.log1p(len(q.split())),
                sum(c.isdigit() for c in q) / max(len(q), 1),
                len(re.findall(r"\d+(?:\.\d+)?", q)),
                q.count(","),
                q.count("?"),
                int("$" in q),
                int("%" in q),
                len(re.findall(r"[.!?]\s", q)),
                len(re.findall(self.CUES, q.lower()))
            ])

        return np.array(rows, float)

    def fit(self, X, y=None):
        self.sc_ = StandardScaler().fit(self._f(X))
        return self

    def transform(self, X):
        return csr_matrix(
            self.sc_.transform(self._f(X))
        )


def _clf():
    return Pipeline([
        ("f", HandFeatures()),
        ("m", LogisticRegression(C=1.0, max_iter=2000))
    ])


def _reg():
    return Pipeline([
        ("f", HandFeatures()),
        ("m", Ridge(alpha=3.0))
    ])


class CostAwareRouter:

    def fit(self, d):

        mc = d["question"].map(is_mc).values
        a, m = d[mc], d[~mc]

        self.mc_ = dict(
            gain=(a.correctness_large - a.correctness_small).mean(),
            ts=a.latency_seconds_small.mean(),
            tl=a.latency_seconds_large.mean()
        )

        self.sw_ = _clf().fit(
            m.question,
            1 - m.correctness_small
        )

        sw = m.correctness_small == 0

        self.gain_if_sw_ = m.correctness_large[sw].mean()

        self.loss_if_sok_ = (
            1 - m.correctness_large[~sw].mean()
        )

        self.ts_ = _reg().fit(
            m.question,
            np.log(m.latency_seconds_small + 1e-3)
        )

        self.tl_ = _reg().fit(
            m.question,
            np.log(m.latency_seconds_large + 1e-3)
        )

        return self

    def stats(self, questions):

        q = pd.Series(list(questions))
        mc = q.map(is_mc).values

        out = pd.DataFrame({
            "is_mc": mc,
            "p_small_wrong": np.nan,
            "exp_gain": np.nan,
            "t_small": np.nan,
            "t_large": np.nan
        })

        out.loc[mc, ["exp_gain", "t_small", "t_large"]] = [
            self.mc_["gain"],
            self.mc_["ts"],
            self.mc_["tl"]
        ]

        if (~mc).any():

            qm = q[~mc]

            sw = self.sw_.predict_proba(qm)[:, 1]

            out.loc[~mc, "p_small_wrong"] = sw

            out.loc[~mc, "exp_gain"] = (
                sw * self.gain_if_sw_
                - (1 - sw) * self.loss_if_sok_
            )

            out.loc[~mc, "t_small"] = np.exp(
                self.ts_.predict(qm)
            )

            out.loc[~mc, "t_large"] = np.exp(
                self.tl_.predict(qm)
            )

        out["extra_latency"] = (
            out.t_large - out.t_small
        ).clip(lower=0)

        return out

    def route(self, questions, lam, stats=None):

        s = self.stats(questions) if stats is None else stats

        return (
            s.exp_gain - lam * s.extra_latency > 0
        ).values

    def explain(self, question, lam):

        s = self.stats([question]).iloc[0]

        score = s.exp_gain - lam * s.extra_latency

        return {
            "format": "multiple choice" if s.is_mc
                      else "math word problem",

            "expected_gain_from_large": round(
                float(s.exp_gain), 3
            ),

            "expected_extra_latency_s": round(
                float(s.extra_latency), 3
            ),

            "score": round(float(score), 3),

            "route_to": "large" if score > 0 else "small"
        }
