#!/usr/bin/env python3
"""Generate coherent soccer tickets for deterministic structural and grid checks."""

import argparse
import json
import random
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from poly_rfq.pricing.physics import (
    Soccer4DModel,
    _dc_grid_4d,
    parse_leg_meta,
    soccer_mask_4d,
)
from poly_rfq.pricing.soccer_study import _fixture
from poly_rfq.types import LegMeta


def _pool():
    def market(pid, title, kind, side="Yes"):
        return LegMeta(
            pid,
            pid,
            side,
            event_id="match",
            category="sports",
            subtype=kind,
            slug="epl-ars-che-2026-12-10-" + pid,
            title=title,
        )

    prefix = "Arsenal vs Chelsea: "
    metas = [
        market("ars", "Will Arsenal win on 2026-12-10?", "moneyline"),
        market("che", "Will Chelsea win on 2026-12-10?", "moneyline"),
        market("draw", "Will Arsenal vs Chelsea end in a draw?", "moneyline"),
        market("btts", prefix + "Both Teams to Score", "btts"),
        market("11", prefix + "Exact score 1-1", "exact_score"),
        market("ht", prefix + "First Half O/U 0.5", "total", "Over"),
        market("sh", prefix + "Second Half O/U 1.5", "total", "Over"),
        market("team", prefix + "Arsenal Team Total O/U 1.5", "total", "Over"),
    ] + [market(f"total{i}", prefix + f"O/U {i}.5", "total", "Over") for i in range(5)]
    return metas + [
        replace(
            m,
            leg_position_id=m.leg_position_id + "-no",
            outcome_side="Under" if m.outcome_side == "Over" else "No",
        )
        for m in metas
    ]


def check(n=100_000):
    rng = random.Random(71215)
    pool = _pool()
    parsed = list(map(parse_leg_meta, pool))
    strengths = [(0.6, 2.2), (1.5, 1.2), (2.9, 0.7), (1, 1), (2.4, 2.4)]
    masks = np.stack([soccer_mask_4d(p, "arsenal", "chelsea") for p in parsed])
    half = len(pool) // 2
    if not np.array_equal(~masks[:half], masks[half:]):
        raise AssertionError("Complement mismatch")
    models = []
    for h, a in strengths:
        grid = _dc_grid_4d(h, a).astype(float)
        grid /= grid.sum()
        prior = Soccer4DModel("arsenal", "chelsea", h, a, 0.44, grid)
        models.append((prior, [float(grid[m].sum()) for m in masks]))
    sources, elapsed = Counter(), []
    for j in range(n):
        model, marginal = models[j % len(models)]
        ids = rng.sample(range(len(pool)), k=2 + j % 7)
        ms = [pool[i] for i in ids]
        legs = [parsed[i] for i in ids]
        ps = [marginal[i] for i in ids]
        start = perf_counter_ns()
        fair, info = _fixture("s2", ms, legs, ps, model, (), {})
        elapsed.append((perf_counter_ns() - start) / 1e6)
        sources[info["source"]] += 1
        reverse, _ = _fixture("s2", ms[::-1], legs[::-1], ps[::-1], model, (), {})
        prefix = np.logical_and.reduce(masks[ids[:-1]])
        truth = float(model.grid_4d[prefix & masks[ids[-1]]].sum())
        if fair is None or reverse != fair or abs(fair - truth) > 1e-12:
            raise AssertionError((ids, fair, reverse, truth, info))
        if not max(0, sum(ps) - len(ps) + 1) - 1e-12 <= fair <= min(ps) + 1e-12:
            raise AssertionError("Frechet bounds")
        if fair > model.grid_4d[prefix].sum() + 1e-12:
            raise AssertionError("Adding a leg increased fair value")
    return dict(
        tickets=n,
        strengths=strengths,
        seed=71215,
        sources=sources,
        grid_p99_ms=float(np.quantile(elapsed, 0.99)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tickets", type=int, default=100_000)
    args = parser.parse_args()
    print(json.dumps(check(args.tickets), indent=2))
