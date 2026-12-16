"""按实听标注评测 Mode 2 最终 SRT。运行 python tools/evaluate_speaker_ownership.py labels.json 字幕目录。

JSON 为对象列表，每项含 track（唯一文件名前缀）、speaker、text、start（秒）。
默认以句首匹配，合并句内的片段可设 interior=true，仅核对覆盖，不计起点误差。
可选 exact=true 要求整句匹配，overlap 指定真叠声组，uncertain=true 保留存疑记录但不计分。
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import unicodedata

if __package__:
    from .compact_subs import parse_srt, parse_ts_range_sec, strip_srt_spk
else:
    from compact_subs import parse_srt, parse_ts_range_sec, strip_srt_spk


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text) if c.isalnum())


def read_track(folder, prefix):
    paths = [p for p in folder.glob("*.srt") if p.stem.startswith(prefix)]
    if len(paths) != 1:
        raise ValueError(f"{prefix} 匹配到 {len(paths)} 个字幕文件，需唯一前缀")
    cues = []
    for _, ts, line in parse_srt(paths[0]):
        role, content = strip_srt_spk(line)
        cues.append((*parse_ts_range_sec(ts), role[1:-1], content))
    return cues


def evaluate(labels, tracks, tolerance=.5, radius=30.):
    events, errors = [], []
    groups = defaultdict(list)
    for label in labels:
        rec = dict(label)
        events.append(rec)
        if label.get("uncertain"):
            rec["status"] = "uncertain"
            continue
        track, role, text = label["track"], label["speaker"], normalize(label["text"])
        if not text or not role:
            raise ValueError(f"缺少有效台词或角色 {label}")
        t = float(label["start"])
        interior = label.get("interior", False)
        matches = []
        for start, end, speaker, phrase in tracks[track]:
            normalized = normalize(phrase)
            match = text in normalized if interior else normalized.startswith(text)
            if label.get("exact"):
                match = text == normalized
            if not match:
                continue
            delta = max(start-t, t-end, 0.) if interior else abs(start-t)
            if delta <= radius:
                matches.append((delta, start, end, speaker))
        near = [x for x in matches if x[0] <= tolerance]
        own = [x for x in matches if x[3] == role]
        if own:
            err, st, en, _ = min(own)
            rec.update(actual_start=st, actual_end=en)
            if not interior:
                errors.append(err)
        if not near:
            rec["status"] = "shifted" if own else "missing"
        elif all(x[3] != role for x in near):
            rec["status"] = "wrong_speaker"
        else:
            rec["status"] = "duplicate" if len(near) > 1 else "hit"
        if label.get("overlap"):
            groups[track, label["overlap"]].append(rec)
    # 真叠声标注要求两句均对上，且输出仍有共同显示区间。
    pairs = [g for g in groups.values() if len({x["speaker"] for x in g}) >= 2]
    kept = sum(all(x["status"] == "hit" for x in g)
               and max(x["actual_start"] for x in g) < min(x["actual_end"] for x in g) for g in pairs)
    counts = Counter(x["status"] for x in events)
    verified = len(events)-counts["uncertain"]
    return dict(verified=verified, counts=dict(counts),
                rates={k:counts[k]/verified if verified else None
                       for k in ("hit","wrong_speaker","duplicate","missing","shifted")},
                timed=len(errors), start_mae=mean(errors) if errors else None,
                overlap_kept=kept, overlap_total=len(pairs), events=events)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("labels", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    tracks = {key: read_track(args.folder,key) for key in {x["track"] for x in labels}}
    result = evaluate(labels, tracks)
    if args.out:
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k != "events"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
