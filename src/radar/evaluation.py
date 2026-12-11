"""Ground-truth evaluation of the opportunity detector on synthetic listings with planted labels."""

from __future__ import annotations

import pandas as pd


def _pr(flagged: pd.Series, truth: pd.Series) -> dict:
    tp = int((flagged & truth).sum())
    precision = tp / max(int(flagged.sum()), 1)
    recall = tp / max(int(truth.sum()), 1)
    return {"precision": round(precision, 3), "recall": round(recall, 3), "flagged": int(flagged.sum())}


def detector_report(scored: pd.DataFrame) -> dict:
    """Precision/recall of each signal level against the planted labels."""
    if "planted_label" not in scored or scored["planted_label"].isna().all():
        return {}
    label = scored["planted_label"].fillna("none")
    under, over = label.eq("underpriced"), label.eq("overpriced")
    sig = scored["signal"]
    top = scored["opportunity_score"].rank(ascending=False, method="first") <= under.sum()
    return {
        "planted": {"underpriced": int(under.sum()), "overpriced": int(over.sum()),
                    "special_sale": int(label.eq("special_sale").sum())},
        "strong": _pr(sig.eq("strong"), under),
        "strong_or_possible": _pr(sig.isin(["strong", "possible"]), under),
        "top_k_by_score": _pr(top, under),
        "overpriced": _pr(sig.eq("overpriced"), over),
        "special_sales_flagged_as_opportunity": int((label.eq("special_sale") & sig.isin(["strong", "possible"])).sum()),
    }
