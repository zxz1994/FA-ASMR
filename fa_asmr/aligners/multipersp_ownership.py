"""双视角逐句证据。SHARED 仅表示两侧各自保留，不能单独证明同步。"""
from __future__ import annotations

from .multipersp_dt import eval_dt_curve


def conflicting_clock(clocks, speaker, t_a, t_b):
    """仅考虑无外推、双向一致、且能唯一指向另一角色的时差冲突。"""
    def offset(sp):
        values = []
        for side,t,sign in (("A",t_a,1), ("B",t_b,-1)):
            hits = [sign*eval_dt_curve(seg,t) for seg in clocks.get((sp,side), ())
                    if seg["src_st"] <= t <= seg["src_en"] and seg.get("z_coh",0.) >= 6.]
            if not hits:
                return None
            values.extend(hits)
        if max(values)-min(values) <= .35:
            return sum(values)/len(values)

    observed = t_b-t_a
    own = offset(speaker)
    if own is None or abs(observed-own) <= 2.5:
        return None
    matches = [sp for sp,side in clocks if side == "A" and sp != speaker
               and (dt := offset(sp)) is not None and abs(dt-observed) <= .35]
    return matches[0] if len(matches) == 1 else None


def contention_fraction(st, en, score, spans):
    """合并遮蔽区间，重复的前景探针只计一次。"""
    covered, cursor = 0., st
    for a, b in sorted((max(a, st), min(b, en)) for a,b,s in spans
                       if s >= score+.25 and a < en and b > st):
        covered += max(0., b-max(cursor,a))
        cursor = max(cursor,b)
    return min(1., covered/max(.001, en-st))


def audibility(ok, q, raw, stolen):
    if not ok:
        return "undetected"
    if stolen:
        return "masked"
    return "clear" if q >= -3.05 and raw >= -3.20 else "weak"


def transition_costs(dominance, pauses, base):
    """边界两侧各至少两句持续强反转，并有停顿或极强反差，才下调该处切换代价。"""
    costs = [base] * len(dominance)
    for i in range(2, len(costs)-1):
        a,b,c,d = dominance[i-2:i+2]
        if a*b > 0 and c*d > 0 and b*c < 0:
            contrast = min(map(abs, (a,b,c,d)))
            if contrast >= 3 and (pauses[i] >= .5 or contrast >= 4.5):
                costs[i] = base * .4
    return costs
