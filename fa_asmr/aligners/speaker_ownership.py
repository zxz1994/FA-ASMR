"""在同一份未扣分发射上比较相互争抢的角色。歧义、齐声和真实分耳叠声保留原解。"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import product

from .multispeaker_acoustic import _clause_summary


@dataclass(frozen=True)
class Candidate:
    start: float
    end: float
    acoustic: float
    ear: float = 0.
    voice: float = 0.
    local: int = 0
    contextual: bool = False

    def support(self):
        # 只有经独白自检的声纹、局部稳定的耳位或两个实词夹定的窗口才提供归属票。
        return (max(-.5, min(.5, self.voice)) +
                .24 * self.local * max(-1., min(1., self.ear)) + .45 * self.contextual)


def local_ear(t, anchors):
    near = sorted((abs(t-mid), diff) for mid, diff in anchors
                  if abs(t-mid) <= 20. and abs(diff) >= .8)[:3]
    if len(near) < 2 or min(d for _, d in near)*max(d for _, d in near) <= 0:
        return 0
    return 1 if near[0][1] > 0 else -1


def _collide(x, y):
    shared = min(x.end, y.end) - max(x.start, y.start)
    return shared > 0 and shared >= .6 * min(x.end-x.start, y.end-y.start)


def shared_peaks(a, b):
    """按音素 ID 和命中帧确认争用，避免仅因字幕时间交叠误判。"""
    left, right = ([p for token in row for p in token.get("_phone_spans", ())] for row in (a,b))
    if len(left) > len(right):
        left,right = right,left
    used = set()
    for tid, st, en in left:
        for k,(other, a0, a1) in enumerate(right):
            if k not in used and tid == other and min(en,a1) > max(st,a0):
                used.add(k)
                break
    return len(used) >= max(2, .6*len(left))


def choose_pair(left, right):
    """第 0 项是原解。只在有独立支持且最优解明显胜出时同时替换两个角色。"""
    a, b = left[0], right[0]
    if not _collide(a, b) or a.ear*b.ear < -.25:
        return 0, 0
    ranked = [(0., 0, 0)]
    for i, j in product(range(len(left)), range(len(right))):
        x, y = left[i], right[j]
        if _collide(x, y):
            continue
        support = x.support()+y.support()-a.support()-b.support()
        if support < .18:
            continue
        gain = support + .4 * (x.acoustic-a.acoustic + y.acoustic-b.acoustic)
        ranked.append((gain, i, j))
    ranked.sort(reverse=True)
    if len(ranked) < 2 or ranked[0][0] - ranked[1][0] < .20:
        return 0, 0
    return ranked[0][1:]


def resolve_competition(results, speakers, tokens, ono, groups, evidence, decode,
                        solo, judge, history=()):
    """只比较孤立的二方争用。先从冻结的候选集评分，再统一提交，拒绝连锁占用。"""
    rows, protected = {}, []
    for sp, items in results.items():
        for i, row in items.items():
            if i < len(ono) and ono[i]:
                continue
            if i < len(speakers) and tuple(speakers[i]) == (sp,):
                rows[i] = row
            else:
                # 齐声和无确定角色的发音不能参与互抢，也不能被拿来填补别人的空档。
                v = _clause_summary(row)
                if not v["skipped"]:
                    protected.append((v["st"], v["en"]))
    info = {i: _clause_summary(row) for i, row in rows.items()}
    ordered = sorted((v["st"], i) for i, v in info.items() if not v["skipped"] and v["dur"] > 0)
    contests, occupied = [], set()
    for pos, (t, i) in enumerate(ordered):
        a = info[i]
        for k in range(pos+1, len(ordered)):
            u, j = ordered[k]
            if u >= a["en"]:
                break
            if speakers[i] == speakers[j]:
                continue
            occupied.update((i,j))
            b = info[j]
            if min(a["en"], b["en"])-u >= .6*min(a["dur"], b["dur"]):
                contests.append((i,j))
    counts = Counter(i for pair in contests for i in pair)
    ears = {s: [] for s in results}
    for t, i in ordered:
        v = info[i]
        if (i not in occupied and v["score"] >= -2.05 and v["dur"] >= .6
                and not any(a < v["en"] and b > t for a,b in protected) and solo(t, v["en"])):
            lr = evidence(i, rows[i])
            if lr["coverage"] >= .9:
                ears[speakers[i][0]].append((t+v["dur"]/2, lr["diff"]))

    def bracket(i):
        # 短行首误占他人长句，而上一行尾及同行后半句可独立限定干净空档。
        if (i-1 not in info or i+1 not in info or len(tokens[i]) > 3
                or groups[i] != groups[i+1] or groups[i] == groups[i-1]
                or speakers[i] != speakers[i+1] or speakers[i] == speakers[i-1]):
            return None
        p, v, n = info[i-1], info[i], info[i+1]
        if (p["skipped"] or n["skipped"] or min(p["score"], n["score"]) < -2.1
                or min(p["dur"], n["dur"]) < .5 or v["en"] > p["st"]-1.
                or not .4 <= n["st"]-p["en"] <= 3.):
            return None
        return p["en"], n["st"]

    def _chain_bounds(i):
        sp = speakers[i]
        lo, hi = 0., None
        for u, k in ordered:
            if k == i or speakers[k] != sp:
                continue
            ek = info[k]["en"]
            if k < i:
                if ek > lo:
                    lo = ek
            elif k > i:
                if hi is None or u < hi:
                    hi = u
        return lo, hi

    def options(i, peer, window, repeated, solo_contest=False):
        sp = speakers[i][0]
        v = info[i]
        pv = info[peer]
        pool = [rows[i]]
        if window:
            pool.append(decode(i, *window))
        pool.extend(prev[sp].get(i, []) for prev in history)
        if repeated and not window:
            for lo, hi in ((max(0.,v["st"]-2.5), v["st"]-.06), (v["en"]+.06, v["en"]+2.5)):
                if hi-lo >= .3:
                    pool.append(decode(i, lo, hi))
        elif solo_contest and not window:
            # 局部同耳单声源冲突：在严守本角色单链单调边界的前提下，于对方发言前后搜索非碰撞落点
            # （同时覆盖短句逃逸与长句首尾误吸剥离）。
            own_lo, own_hi = _chain_bounds(i)
            radius = 12.0
            min_win = max(0.30, min(0.80, 0.45 * v["dur"]))
            # 1) 对方发言之前（含剥离尾部误吸）
            b_lo = max(own_lo, min(v["st"] - 1.5, pv["st"] - radius))
            b_hi = pv["st"] - 0.04
            if own_hi is not None:
                b_hi = min(b_hi, own_hi)
            if b_hi - b_lo >= min_win:
                cand_b = decode(i, b_lo, b_hi)
                if cand_b:
                    pool.append(cand_b)
            # 2) 对方发言之后（含剥离句首误吸）
            a_lo = max(own_lo, pv["en"] + 0.04)
            a_hi = max(v["en"] + 1.5, pv["en"] + radius)
            if own_hi is not None:
                a_hi = min(a_hi, own_hi)
            if a_hi - a_lo >= min_win:
                cand_a = decode(i, a_lo, a_hi)
                if cand_a:
                    pool.append(cand_a)

        choices, kept = [], []
        # 只有双锚点夹定且原处为另一人长句内的数帧短峰，才采用互斥后得分。
        # 单音节常复用别人的辅音或元音，直接取原始峰值会抹掉这项竞争证据。
        fragment = (window is not None and len(tokens[i]) == 1 and v["dur"] <= .10
                    and v["score"] <= -2.5 and info[peer]["dur"] >= 1.
                    and info[peer]["score"] >= -2.)
        max_dur = max(3.5, min(12.0, v["dur"] * 1.4 + 1.0)) if solo_contest else 3.0
        max_shift = 15.0 if window else (12.0 if solo_contest else 3.0)
        cov_floor = 0.70 if solo_contest else 0.99
        ov_st, ov_en = max(v["st"], pv["st"]), min(v["en"], pv["en"])
        has_ov_zone = (ov_en - ov_st) >= 0.35 and solo(ov_st, ov_en)
        for idx, row in enumerate(pool):
            r = _clause_summary(row)
            st, en = r["st"], r["en"]
            if idx and (r["skipped"] or len(row) != len(rows[i]) or not .039 <= r["dur"] <= max_dur
                        or abs(v["st"]-st) > max_shift
                        or any(abs(st-x.start) < .10 and abs(en-x.end) < .10 for x in choices)):
                continue
            inside = bool(window and window[0] <= st < en <= window[1])
            lr = evidence(i, row)
            sc = max(lr["mean_l"], lr["mean_r"])
            if lr["coverage"] < cov_floor or lr["valid_phonemes"] < 2:
                if not idx:
                    return [], []
                continue
            if fragment and not idx:
                sc = max(-3.5, min(sc, v["score"]))
            if idx:
                if sc < (-3.2 if fragment else -2.5) or (window and not inside):
                    continue
                if not fragment and r["dur"] < .10:
                    continue
                # 禁止跨过同角色的正文，或把竞争转移给第三句。
                if any(a < en and b > st for a,b in protected):
                    continue
                if any((min(en, info[k]["en"])-max(st,u) > .02 or
                        (speakers[k] == speakers[i] and ((k < i and u > st) or (k > i and u < st))))
                       for u,k in ordered if k != i):
                    continue
            voice = 0.
            if judge.ready and r["dur"] >= .35 and solo(st,en):
                voice = judge.margin_for(st,en,sp) or 0.
                # 若原解本身较长、仅首/尾局部撞进对方独白区，按冲突重叠区本身的声纹边际分暴露误吸证据
                if idx == 0 and solo_contest and has_ov_zone:
                    ov_v = judge.margin_for(ov_st, ov_en, sp)
                    if ov_v is not None and ov_v < -0.10:
                        voice = min(voice, ov_v)
            choices.append(Candidate(st,en,sc,lr["diff"],voice,local_ear((st+en)/2,ears[sp]),inside))
            kept.append(row)
        return choices, kept

    proposals = {}
    tested = 0
    for i,j in contests:
        if counts[i] != 1 or counts[j] != 1:
            continue
        wi, wj = bracket(i), bracket(j)
        repeated = tokens[i] == tokens[j] and len(tokens[i]) <= 6 and abs(i-j) <= 6
        ov_st, ov_en = max(info[i]["st"], info[j]["st"]), min(info[i]["en"], info[j]["en"])
        is_solo_contest = False
        if not (wi or wj or repeated) and (ov_en - ov_st) >= 0.12 and solo(ov_st, ov_en):
            lri = evidence(i, rows[i])
            lrj = evidence(j, rows[j])
            if lri["diff"] * lrj["diff"] >= -0.25:
                sc_i, sc_j = info[i]["score"], info[j]["score"]
                if (
                    judge.ready
                    or abs(sc_i - sc_j) >= 1.2
                    or min(sc_i, sc_j) < -2.3
                    or local_ear((info[i]["st"] + info[i]["en"]) / 2, ears[speakers[i][0]]) != 0
                    or local_ear((info[j]["st"] + info[j]["en"]) / 2, ears[speakers[j][0]]) != 0
                ):
                    is_solo_contest = True
        # 不同台词也可能争用同一批音素，复用各轮已解码位置或局部单声源逃逸窗作为候选。
        if not (wi or wj or repeated or is_solo_contest or (history and shared_peaks(rows[i], rows[j]))):
            continue
        left, li = options(i, j, wi, repeated, solo_contest=is_solo_contest)
        right, rj = options(j, i, wj, repeated, solo_contest=is_solo_contest)
        if not left or not right or len(left)+len(right) == 2:
            continue
        tested += 1
        x,y = choose_pair(left,right)
        if x or y:
            proposals[i,j] = [(ci, c[n], pool[n]) for ci,c,pool,n in
                              ((i,left,li,x),(j,right,rj,y)) if n]
    changes = []
    for pair, moves in proposals.items():
        if any(_collide(c,d) for _,c,_ in moves for key,other in proposals.items()
               if key != pair for _,d,_ in other):
            continue
        for ci, cand, row in moves:
            results[speakers[ci][0]][ci] = row
            changes.append((ci, info[ci]["st"], cand.start))
    return dict(contests=len(contests), compared=tested, changes=changes)
