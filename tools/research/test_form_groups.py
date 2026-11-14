#!/usr/bin/env python3
"""The past runs give the shape of the speed-by-slope curve and one form factor (today's pace
against theirs) sets its level. On TORX 2026 section 1, after TORX100 2025, the past climbed steep
slopes relatively faster and descended relatively slower than today, which one factor can't fix.
Does a form factor of its own for descents, the flat and climbs help?

    python tools/research/test_form_groups.py ACTIVITIES_FOLDER [--finish]

Variants ("current" is the field as it is, one form factor for every slope):
- G g, K k: slopes steeper than g % down or up and the ones in between each get a form factor of
  their own, from today's observations on those slopes only (same averaging as today's); until a
  group has 8 observations it takes the overall one, and with n observations it moves from the
  overall one towards its own by n / (n + k) (k 0: all the way at once).

The six races of benchmark.py (past: the other five races) and the activities of 25 km or more
(virtual checkpoints) and 50 km or more (checkpoints where the runner stopped), each with
everything before it as the watch would remember it. Course profile on, with and without the
past; times rounded as the watch shows them. With --finish: the time to the finish instead,
every 10 minutes from the first checkpoint on, adding up the slopes all the way (not smoothed,
not rounded), against the moving time it really took.

Result (November 2026), the hour before each checkpoint, with the past: the six races 3.03 ->
2.89-2.90 min, but nearly all of it from STL25 (3.48 -> 2.40-2.66, a short race whose past is
the ultras), while La Via di Annibale gets worse (3.54 -> 3.68-3.83) and the other four move by
0.1 or less (section 1: 2.07 -> 1.92-2.00); the 129 activities of 25 km or more 3.94 -> 3.92-3.97;
the 28 of 50 km or more 4.60 -> 4.55-4.59. Without the past nothing changes (there is no past
shape to correct). Even the best (G 3, K 100) doesn't make the past help on the races (2.90,
as without it) or on the activities (3.92 against 3.88 without it).

To the finish (--finish, % of the moving time left, with the past): the six races 14.8% ->
14.8-15.6% (section 1 42 -> 41-55 min, La Via di Annibale 59 -> 62-76), the 129 activities
14.5% -> 14.4-14.5%, the 28 long ones 17.5% -> 17.6-17.9%: no better either. There the past does
help the current field, unlike for the next checkpoint: races 15.3% -> 14.8% (section 1 57 -> 42
min, Tor des Géants 390 -> 375), the 28 long activities 18.0% -> 17.5%, the 129 14.6% -> 14.5%.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import benchmark as B  # noqa: E402
import benchmark_activities as BA  # noqa: E402
import benchmark_trend as BT  # noqa: E402
import predictors as P  # noqa: E402
import scenario as S  # noqa: E402
from wpeta import model as M  # noqa: E402
from wpeta.field import shown_seconds  # noqa: E402

# name: (G, K); None is today's field
VARIANTS = {
    "current": None,
    "G 3, K 0": (3.0, 0.0),
    "G 3, K 30": (3.0, 30.0),
    "G 3, K 100": (3.0, 100.0),
    "G 8, K 0": (8.0, 0.0),
    "G 8, K 30": (8.0, 30.0),
}


def group_of(grade_pct: float, g: float) -> int:
    return 0 if grade_pct < -g else 2 if grade_pct > g else 1


class GroupModel(M.SpeedGradeModel):
    """build_curve with the past's paces divided by each slope group's form factor."""

    def __init__(self, g: float) -> None:
        super().__init__()
        self.g = g
        self.forms = [1.0, 1.0, 1.0]
        self._group = [group_of(M.bin_center(i), g) for i in range(M.NUM_BINS)]

    def set_forms(self, forms) -> None:
        if any(abs(a - b) > 0.005 for a, b in zip(forms, self.forms)):
            self.forms = list(forms)
            self._curve = None

    def build_curve(self, use_run: bool, form: float) -> list[float]:
        if not use_run:
            return super().build_curve(use_run, form)
        saved = self.stored.paces
        # the past's paces as the original curve, dividing them by today's overall form, needs
        # them to come out divided by their group's
        self.stored.paces = [p * form / self.forms[self._group[i]] for i, p in enumerate(saved)]
        try:
            return super().build_curve(use_run, form)
        finally:
            self.stored.paces = saved


class GroupEstimator(M.EtaEstimator):
    def __init__(self, model: GroupModel, k: float) -> None:
        self.k = k
        super().__init__(model)

    def reset(self) -> None:
        super().reset()
        self._gpred = [0.0, 0.0, 0.0]
        self._gact = [0.0, 0.0, 0.0]
        self._gcount = [0, 0, 0]
        self.model.set_forms([1.0, 1.0, 1.0])

    def observe(self, grade_pct: float, speed: float, dist: float) -> None:
        super().observe(grade_pct, speed, dist)  # today's overall form, into model.form
        gi = group_of(grade_pct, self.model.g)
        pred = dist / self.model.predict_prior(grade_pct)
        act = dist / speed
        if self._gcount[gi] == 0:
            self._gpred[gi], self._gact[gi] = pred, act
        else:
            self._gpred[gi] += (pred - self._gpred[gi]) * self.ALPHA
            self._gact[gi] += (act - self._gact[gi]) * self.ALPHA
        self._gcount[gi] += 1
        overall = self.model.form
        lo, hi = self.FORM_RANGE_PRIOR if self.model.has_prior() else self.FORM_RANGE_DEFAULT
        forms = []
        for j in range(3):
            n = self._gcount[j]
            if n < self.MIN_OBS or self._gact[j] <= 0:
                forms.append(overall)
                continue
            own = M.clamp(self._gpred[j] / self._gact[j], lo, hi)
            forms.append(overall + (own - overall) * n / (n + self.k))
        self.model.set_forms(forms)


def predictor(variant: str, past):
    p = P.HowFar(past=past, raceday=True)
    spec = VARIANTS[variant]
    if spec is None:
        return p
    g, k = spec
    p.model = GroupModel(g)
    if past is not None:
        p.model.stored = past
    p.est = GroupEstimator(p.model, k)
    return p


def score(race, variant, past, first_wp=None):
    rows = S.run(race, predictor(variant, past), trail_ahead=True, first_wp=first_wp)
    rows = [(t, k, dn, shown_seconds(eta), act, am) for t, k, dn, eta, act, am in rows]
    if not any(am <= 3600 for *_, am in rows):
        return None
    return S.score(rows)


FINISH_EVERY = 600.0  # s of race time between predictions of the finish


def finish_rows(race, pr, first_wp=None):
    """Every FINISH_EVERY s: (share of the moving time done, predicted s to the finish minus the
    moving s it really took, moving s left). The prediction adds up the slopes all the way, as the
    field does over its legs; stops left out."""
    wps = race.waypoints
    first_wp = S.first_scored(wps) if first_wp is None else first_wp
    last = max(j for j in race.arrival if j not in race.skip)
    t_end, s_end = race.arrival[last]
    total_moving = t_end - race.points[0].t - s_end
    end = wps[last].course_dist
    rows, k, next_eval = [], 0, 0.0
    for i, p in enumerate(race.points):
        pr.observe(p.t, p.dist, p.alt)
        while k < len(wps) and p.dist >= wps[k].act_dist:
            k += 1
        if k > last:
            break
        if k < first_wp:
            continue
        wp, prev = wps[k], wps[k - 1]
        frac = (p.dist - prev.act_dist) / max(1.0, wp.act_dist - prev.act_dist)
        cd = prev.course_dist + frac * (wp.course_dist - prev.course_dist)
        dn = wp.course_dist - cd
        if dn <= 0:
            continue
        # as the replay does: keeps the predictor's distance ratio and steep pooling up to date
        pr.predict(S.Ctx(p.t, p.dist, p.alt, dn, wps[-1].course_dist - cd, race.elev.at(wp.course_dist),
                         S.chunks_ahead(race.elev, cd, wp.course_dist), k, True))
        if p.t < next_eval:
            continue
        next_eval = p.t + FINISH_EVERY
        s = pr.scale.ratio
        pred = sum(length * s / (pr.model.predict(g / s) * pr.est.fatigue) for length, g in S.chunks_ahead(race.elev, cd, end))
        left = t_end - p.t - (s_end - race.stops[i])
        if left > 0:
            rows.append((1 - left / total_moving, pred - left, left))
    return rows


def finish_score(rows) -> dict:
    """Minutes off on average, and as a share of the time left, over the whole run and over its
    first, middle and last third (of the moving time)."""
    out = {}
    for name, lo, hi in (("all", 0, 1), ("first", 0, 1 / 3), ("middle", 1 / 3, 2 / 3), ("last", 2 / 3, 1)):
        r = [(e, left) for done, e, left in rows if lo <= done < hi]
        out[f"min_{name}"] = sum(abs(e) for e, _ in r) / len(r) / 60 if r else float("nan")
        out[f"pct_{name}"] = sum(abs(e) / left for e, left in r) / len(r) * 100 if r else float("nan")
        out[f"bias_{name}"] = sum(e / left for e, left in r) / len(r) * 100 if r else float("nan")
    return out


def score_finish(race, variant, past, first_wp=None):
    rows = finish_rows(race, predictor(variant, past), first_wp)
    return finish_score(rows) if rows else None


def race_job(key):
    race = B.race(key)
    past = B.past_layer(key)
    if FINISH:
        return "races", key, {(v, w): score_finish(race, v, B.past_layer(key) if w else None) for v in VARIANTS for w in (False, True)}
    return "races", key, {(v, w): score(race, v, past if w else None) for v in VARIANTS for w in (False, True)}


def activity_job(args):
    group, path, past, stops = args
    pts = BA.load(Path(path))
    race = S.race_from_stops(Path(path).name, pts)[0] if stops else BA.as_race(Path(path).name, pts)
    sc = score_finish if FINISH else score
    return group, Path(path).name, {(v, w): sc(race, v, BT.layer_of(past) if w else None, first_wp=1)
                                    for v in VARIANTS for w in (False, True)}


FINISH = "--finish" in sys.argv


def summarize_finish(res) -> None:
    for group, runs in res.items():
        for w in (True, False):
            rs = {n: r for n, r in runs.items() if all(r[(v, w)] for v in VARIANTS)}
            print(f"\n{group}, {'with' if w else 'without'} the past, to the finish: {len(rs)}"
                  "   (minutes off, % of the time left; all / first, middle, last third)")
            for v in VARIANTS:
                s = [r[(v, w)] for r in rs.values()]
                avg = lambda m: sum(x[m] for x in s if x[m] == x[m]) / max(1, sum(1 for x in s if x[m] == x[m]))  # noqa: E731
                per = "  ".join(f"{n} {r[(v, w)]['min_all']:.0f}" for n, r in rs.items()) if group == "races" else ""
                print(f"  {v:<11} {avg('min_all'):5.1f} min {avg('pct_all'):4.1f}%  thirds {avg('pct_first'):4.1f} "
                      f"{avg('pct_middle'):4.1f} {avg('pct_last'):4.1f}%  bias {avg('bias_all'):+5.1f}%   {per}")


def main() -> int:
    folder = sys.argv[1]
    todo = [(race_job, k) for k in B.RACES]
    for p, past in BT.history(folder, 25):
        todo.append((activity_job, ("activities of 25 km or more", p, past, False)))
    for p, past in BT.history(folder, 50):
        todo.append((activity_job, ("activities of 50 km or more, checkpoints at stops", p, past, True)))
    res: dict = {}
    with ProcessPoolExecutor(8) as ex:
        futs = [ex.submit(f, a) for f, a in todo]
        for f in futs:
            group, name, sc = f.result()
            res.setdefault(group, {})[name] = sc
    if FINISH:
        summarize_finish(res)
        return 0
    for group, runs in res.items():
        for w in (True, False):
            rs = {n: r for n, r in runs.items() if all(r[(v, w)] for v in VARIANTS)}
            print(f"\n{group}, {'with' if w else 'without'} the past: {len(rs)}")
            for v in VARIANTS:
                s = [r[(v, w)] for r in rs.values()]
                avg = lambda m: sum(x[m] for x in s if x[m] == x[m]) / max(1, sum(1 for x in s if x[m] == x[m]))  # noqa: E731
                per = "  ".join(f"{n} {r[(v, w)]['mae_hour']:.2f}" for n, r in rs.items()) if group == "races" else ""
                print(f"  {v:<11} 1h {avg('mae_hour'):5.2f}  <5 {avg('within5_hour') * 100:3.0f}%  "
                      f"2km {avg('mae_2000'):4.2f}  bias {avg('bias_hour'):+5.2f}   {per}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
