# -*- coding: utf-8 -*-
"""FA-ASMR Stage 1 — 官方日文 ASMR PDF 台本探查与清洗提取工具（支持竖排/分栏/颜色分角色）。

核心子命令：
  1. inspect : 探查 PDF 版式（横/竖排）、页尺寸、字号分布与 RGB 颜色频次样句（输出 JSON，便于确认角色颜色映射）
  2. extract : 按竖排 x 聚类（右→左列、上→下字）/ 横排行序提取纯发音台本，支持颜色识角色（输出 〖角色名〗）、
               联合页码过滤、底边跨列续行拼接、竖排标点转横排与内联注音 漢字（かんじ）→ {漢字|かんじ} 规范化。

依赖说明：
  核心排版聚类与清洗逻辑为纯标准库实现；仅读取真实 PDF 文件时需要 PyMuPDF（pip install pymupdf）。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

_VERT_PUNCT_TABLE = str.maketrans({
    "︙": "…",
    "⋮": "…",
    "︰": "…",
    "︵": "（",
    "︶": "）",
    "︷": "｛",
    "︸": "｝",
    "︹": "〔",
    "︺": "〕",
    "︻": "【",
    "︼": "】",
    "︽": "《",
    "︾": "》",
    "︿": "〈",
    "﹀": "〉",
    "﹁": "「",
    "﹂": "」",
    "﹃": "『",
    "﹄": "』",
    "︑": "、",
    "︒": "。",
    "︐": "，",
    "︔": "；",
    "︓": "：",
    "︕": "！",
    "︖": "？",
    "︱": "—",
    "︲": "ー",
})

_PAGE_NUM_RE = re.compile(r"^\s*(?:[-—–・/]\s*)?(?:[Pp]\.?\s*)?\d{1,4}(?:\s*/\s*\d{1,4})?(?:\s*[-—–・])?\s*$")
_INLINE_RUBY_PAREN_RE = re.compile(
    r"([\u4E00-\u9FFF\u3400-\u4DBF々ヶヵ]+)[（(]([\u3041-\u309F\u30A0-\u30FFー～〜]+)[）)]"
)
_TERMINAL_PUNCT = frozenset("。！？!?♡♥♪…―—」』】）)")
_IGNORE_ROLES = frozenset({"IGNORE", "SKIP", "DROP", "SE", "NONE"})


@dataclass
class TextSpan:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    size: float
    color: str  # "#rrggbb" lowercase
    page: int = 1

    @property
    def x_center(self) -> float:
        return (self.x0 + self.x1) * 0.5

    @property
    def y_center(self) -> float:
        return (self.y0 + self.y1) * 0.5


@dataclass
class ColumnBlock:
    spans: List[TextSpan] = field(default_factory=list)
    x_center: float = 0.0
    y0: float = 0.0
    y1: float = 0.0
    color: str = "#000000"
    tier: int = 0

    @property
    def text(self) -> str:
        return "".join(s.text for s in self.spans)


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def int_color_to_hex(color_int: Any) -> str:
    """将 PyMuPDF 的整数 RGB（如 0xFF0000）或 #RRGGBB 规范化为小写 '#rrggbb'。"""
    if isinstance(color_int, str):
        s = color_int.strip().lower()
        if s.startswith("#") and len(s) == 7:
            return s
        if s.startswith("0x"):
            color_int = int(s, 16)
        else:
            color_int = int(s)
    val = int(color_int) & 0xFFFFFF
    return f"#{val:06x}"


def normalize_vertical_punctuation(text: str) -> str:
    """将竖排标点与括弧规范化为横排标准字符。"""
    if not text:
        return ""
    return text.translate(_VERT_PUNCT_TABLE)


def handle_inline_ruby(text: str, mode: str = "convert") -> str:
    """处理台本中 漢字（かんじ） 形态的内联注音。

    mode:
      - convert: 转为 FA-ASMR 原生识别的 {漢字|かんじ}
      - strip  : 剥除括号读音，仅保留 漢字
      - keep   : 原样保留
    """
    if not text or mode == "keep":
        return text
    if mode == "strip":
        return _INLINE_RUBY_PAREN_RE.sub(r"\1", text)
    return _INLINE_RUBY_PAREN_RE.sub(r"{\1|\2}", text)


def parse_color_map(raw: Optional[str]) -> Dict[str, str]:
    """解析颜色角色映射（支持 JSON 文件路径、JSON 字符串或 '#000000=澄華,#ff0000=天音' 格式）。"""
    if not raw or not str(raw).strip():
        return {}
    s = str(raw).strip()
    if os.path.isfile(s):
        with open(s, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"颜色映射 JSON 必须为对象: {s}")
        return {int_color_to_hex(k): str(v).strip() for k, v in data.items()}
    if s.startswith("{"):
        data = json.loads(s)
        if not isinstance(data, dict):
            raise ValueError("颜色映射 JSON 字符串必须为对象")
        return {int_color_to_hex(k): str(v).strip() for k, v in data.items()}

    out: Dict[str, str] = {}
    for pair in re.split(r"[,，;；]+", s):
        pair = pair.strip()
        if not pair:
            continue
        if "=" not in pair:
            raise ValueError(f"无效颜色映射项（期望 #RRGGBB=角色名）: {pair!r}")
        k, v = pair.split("=", 1)
        out[int_color_to_hex(k)] = v.strip()
    return out


def parse_page_range(raw: Optional[str], total_pages: int) -> List[int]:
    """解析 1-based 页码范围（如 '1-5,8,10-12'）为有序 1-based 页号列表。"""
    if not raw or not str(raw).strip():
        return list(range(1, total_pages + 1))
    pages: List[int] = []
    seen = set()
    for part in re.split(r"[,，\s]+", str(raw).strip()):
        if not part:
            continue
        if "-" in part:
            a_s, b_s = part.split("-", 1)
            a = max(1, int(a_s)) if a_s.strip() else 1
            b = min(total_pages, int(b_s)) if b_s.strip() else total_pages
            for p in range(a, b + 1):
                if 1 <= p <= total_pages and p not in seen:
                    seen.add(p)
                    pages.append(p)
        else:
            p = int(part)
            if 1 <= p <= total_pages and p not in seen:
                seen.add(p)
                pages.append(p)
    return pages


def is_page_number_span(
    span: TextSpan,
    page_height: float,
    footer_y_ratio: float = 0.88,
    header_y_ratio: float = 0.08,
    max_font_size: float = 10.5,
) -> bool:
    """联合位置 + 字号 + 纯数字形态判定页码，避免硬切误伤底行正文。"""
    txt = span.text.strip()
    if not txt or not _PAGE_NUM_RE.match(txt):
        return False
    if span.size >= float(max_font_size):
        return False
    if page_height <= 0:
        return False
    near_bottom = span.y0 >= page_height * float(footer_y_ratio)
    near_top = span.y1 <= page_height * float(header_y_ratio)
    return bool(near_bottom or near_top)


def detect_writing_direction(spans: Sequence[TextSpan]) -> str:
    """根据字符框宽高比与相邻跨度位移自动判定页面主排版方向（vertical / horizontal）。"""
    if not spans:
        return "horizontal"
    vert_votes = 0
    horiz_votes = 0
    for s in spans:
        t = s.text.strip()
        if len(t) < 2:
            continue
        w = max(0.1, s.x1 - s.x0)
        h = max(0.1, s.y1 - s.y0)
        if h > w * 1.35:
            vert_votes += len(t)
        elif w > h * 1.35:
            horiz_votes += len(t)
    if vert_votes == 0 and horiz_votes == 0:
        # 逐字独立 span 的竖排 PDF：统计同 x 竖向延续 vs 同 y 横向延续
        xs = Counter(round(s.x_center / 6.0) for s in spans)
        ys = Counter(round(s.y_center / 6.0) for s in spans)
        v_score = sum(c for c in xs.values() if c >= 3)
        h_score = sum(c for c in ys.values() if c >= 3)
        return "vertical" if v_score > h_score else "horizontal"
    return "vertical" if vert_votes >= horiz_votes else "horizontal"


def _dominant_color(spans: Sequence[TextSpan]) -> str:
    counts: Counter[str] = Counter()
    for s in spans:
        w = len(s.text.strip())
        if w > 0:
            counts[s.color] += w
    return counts.most_common(1)[0][0] if counts else "#000000"


def cluster_vertical_columns(
    spans: Sequence[TextSpan],
    col_tol: float = 5.5,
    page_height: float = 595.0,
    tiers: int = 1,
) -> List[ColumnBlock]:
    """将竖排 span 按 x_center 聚类成列（支持上下分栏 tiers>=2），按右→左、上→下排序。"""
    if not spans:
        return []
    n_tiers = max(1, int(tiers))
    tier_h = (page_height / n_tiers) if page_height > 0 else 1e9

    tiered_buckets: List[List[TextSpan]] = [[] for _ in range(n_tiers)]
    for s in spans:
        ti = min(n_tiers - 1, max(0, int(s.y_center // tier_h))) if n_tiers > 1 else 0
        tiered_buckets[ti].append(s)

    columns: List[ColumnBlock] = []
    for ti, bucket in enumerate(tiered_buckets):
        if not bucket:
            continue
        # 按 x 降序（从右到左）贪心聚类
        ordered = sorted(bucket, key=lambda sp: (-sp.x_center, sp.y0))
        clusters: List[List[TextSpan]] = []
        centers: List[float] = []
        for sp in ordered:
            placed = False
            for idx, cx in enumerate(centers):
                if abs(sp.x_center - cx) <= float(col_tol):
                    clusters[idx].append(sp)
                    centers[idx] = sum(x.x_center for x in clusters[idx]) / len(clusters[idx])
                    placed = True
                    break
            if not placed:
                clusters.append([sp])
                centers.append(sp.x_center)

        paired = sorted(zip(centers, clusters), key=lambda item: -item[0])
        for cx, cl in paired:
            cl.sort(key=lambda sp: (sp.y0, -sp.x0))
            columns.append(
                ColumnBlock(
                    spans=cl,
                    x_center=cx,
                    y0=min(sp.y0 for sp in cl),
                    y1=max(sp.y1 for sp in cl),
                    color=_dominant_color(cl),
                    tier=ti,
                )
            )
    return columns


def cluster_horizontal_lines(
    spans: Sequence[TextSpan],
    line_tol: float = 5.0,
) -> List[ColumnBlock]:
    """将横排 span 按 y_center 聚类成行，按上→下、左→右排序。"""
    if not spans:
        return []
    ordered = sorted(spans, key=lambda sp: (sp.y_center, sp.x0))
    clusters: List[List[TextSpan]] = []
    centers: List[float] = []
    for sp in ordered:
        placed = False
        for idx, cy in enumerate(centers):
            if abs(sp.y_center - cy) <= float(line_tol):
                clusters[idx].append(sp)
                centers[idx] = sum(x.y_center for x in clusters[idx]) / len(clusters[idx])
                placed = True
                break
        if not placed:
            clusters.append([sp])
            centers.append(sp.y_center)

    blocks: List[ColumnBlock] = []
    for cy, cl in sorted(zip(centers, clusters), key=lambda item: item[0]):
        cl.sort(key=lambda sp: sp.x0)
        blocks.append(
            ColumnBlock(
                spans=cl,
                x_center=sum(sp.x_center for sp in cl) / len(cl),
                y0=min(sp.y0 for sp in cl),
                y1=max(sp.y1 for sp in cl),
                color=_dominant_color(cl),
                tier=0,
            )
        )
    return blocks


def assemble_page_lines(
    blocks: Sequence[ColumnBlock],
    *,
    direction: str = "vertical",
    page_height: float = 595.0,
    color_map: Optional[Dict[str, str]] = None,
    ruby_mode: str = "convert",
    unwrap_bottom_ratio: float = 0.88,
    unwrap_top_ratio: float = 0.16,
    active_speaker: Optional[str] = None,
) -> Tuple[List[str], Optional[str]]:
    """将聚类后的列/行块拼装为规范化台本行（含颜色角色标签、底边跨列续行拼接与标点/注音清洗）。"""
    cmap = color_map or {}
    out_lines: List[str] = []
    cur_speaker = active_speaker
    prev_meta: Optional[Dict[str, Any]] = None

    for blk in blocks:
        # 按颜色过滤被标记为 IGNORE/SE 的 span
        kept_spans: List[TextSpan] = []
        for sp in blk.spans:
            role = cmap.get(sp.color)
            if role and role.upper() in _IGNORE_ROLES:
                continue
            kept_spans.append(sp)
        if not kept_spans:
            continue

        raw_txt = "".join(sp.text for sp in kept_spans).strip()
        if not raw_txt:
            continue
        norm_txt = handle_inline_ruby(normalize_vertical_punctuation(raw_txt), mode=ruby_mode)
        dom_color = _dominant_color(kept_spans)
        spk = cmap.get(dom_color)
        if spk and spk.upper() in _IGNORE_ROLES:
            continue

        can_unwrap = False
        if direction == "vertical" and prev_meta is not None and page_height > 0:
            same_tier = prev_meta["tier"] == blk.tier
            same_spk = prev_meta["speaker"] == (spk or cur_speaker)
            prev_hit_bottom = prev_meta["y1"] >= page_height * float(unwrap_bottom_ratio)
            curr_from_top = blk.y0 <= page_height * float(unwrap_top_ratio)
            prev_text = out_lines[-1] if out_lines else ""
            no_terminal = bool(prev_text) and (prev_text[-1] not in _TERMINAL_PUNCT)
            if same_tier and same_spk and prev_hit_bottom and curr_from_top and no_terminal:
                can_unwrap = True

        if can_unwrap and out_lines:
            out_lines[-1] = out_lines[-1] + norm_txt
            prev_meta["y1"] = blk.y1
            continue

        if spk and spk != cur_speaker:
            out_lines.append(f"〖{spk}〗")
            cur_speaker = spk

        out_lines.append(norm_txt)
        prev_meta = {
            "y0": blk.y0,
            "y1": blk.y1,
            "tier": blk.tier,
            "speaker": cur_speaker,
        }

    return out_lines, cur_speaker


def _load_pdf_pages_fitz(
    pdf_path: str,
    page_spec: Optional[str] = None,
) -> Tuple[int, List[Dict[str, Any]]]:
    """使用 PyMuPDF (fitz) 读取指定页的原始 span 几何信息。"""
    try:
        import fitz  # type: ignore
    except ImportError as e:
        raise RuntimeError(
            "读取 PDF 需要 PyMuPDF，请先安装: pip install pymupdf"
        ) from e

    doc = fitz.open(pdf_path)
    try:
        total = len(doc)
        target_pages = parse_page_range(page_spec, total)
        pages_out: List[Dict[str, Any]] = []
        for pno in target_pages:
            page = doc[pno - 1]
            rect = page.rect
            pdict = page.get_text("dict")
            spans: List[TextSpan] = []
            for block in pdict.get("blocks", []):
                if block.get("type", 0) != 0:
                    continue
                for line in block.get("lines", []):
                    for sp in line.get("spans", []):
                        txt = sp.get("text", "")
                        if not txt or not txt.strip():
                            continue
                        x0, y0, x1, y1 = sp["bbox"]
                        spans.append(
                            TextSpan(
                                text=txt,
                                x0=float(x0),
                                y0=float(y0),
                                x1=float(x1),
                                y1=float(y1),
                                size=float(sp.get("size", 10.0)),
                                color=int_color_to_hex(sp.get("color", 0)),
                                page=pno,
                            )
                        )
            pages_out.append({
                "page": pno,
                "width": float(rect.width),
                "height": float(rect.height),
                "spans": spans,
            })
        return total, pages_out
    finally:
        doc.close()


def inspect_pdf_pages(total_pages: int, pages_data: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """汇总 PDF 排版方向、字号分布、颜色统计与示例文本，辅助 Agent 快速决策映射规则。"""
    color_counts: Counter[str] = Counter()
    color_samples: Dict[str, List[str]] = {}
    size_counts: Counter[float] = Counter()
    dir_counts: Counter[str] = Counter()
    page_num_hits = 0

    for p in pages_data:
        spans: List[TextSpan] = p["spans"]
        ph = float(p["height"])
        dir_counts[detect_writing_direction(spans)] += 1
        for sp in spans:
            if is_page_number_span(sp, ph):
                page_num_hits += 1
                continue
            txt = normalize_vertical_punctuation(sp.text.strip())
            if not txt:
                continue
            color_counts[sp.color] += len(txt)
            size_counts[round(sp.size, 1)] += len(txt)
            samples = color_samples.setdefault(sp.color, [])
            if len(samples) < 4 and len(txt) >= 2 and txt not in samples:
                samples.append(txt[:40])

    dominant_dir = dir_counts.most_common(1)[0][0] if dir_counts else "horizontal"
    return {
        "total_pages": total_pages,
        "inspected_pages": len(pages_data),
        "dominant_direction": dominant_dir,
        "direction_votes": dict(dir_counts),
        "page_sizes": [
            {"page": p["page"], "width": round(p["width"], 1), "height": round(p["height"], 1)}
            for p in pages_data[:3]
        ],
        "detected_page_numbers": page_num_hits,
        "font_sizes": [
            {"size": sz, "chars": cnt} for sz, cnt in size_counts.most_common(8)
        ],
        "colors": [
            {"hex": hx, "chars": cnt, "samples": color_samples.get(hx, [])}
            for hx, cnt in color_counts.most_common(12)
        ],
    }


def extract_script_from_pages(
    pages_data: Sequence[Dict[str, Any]],
    *,
    direction: str = "auto",
    col_tol: float = 5.5,
    line_tol: float = 5.0,
    tiers: int = 1,
    color_map: Optional[Dict[str, str]] = None,
    ruby_mode: str = "convert",
    footer_y_ratio: float = 0.88,
    max_page_num_size: float = 10.5,
) -> Tuple[List[str], Dict[str, Any]]:
    """从多页 span 数据提取完整清洗后的日文台本行列表及统计信息。"""
    all_lines: List[str] = []
    cur_speaker: Optional[str] = None
    filtered_page_nums = 0
    used_dirs: Counter[str] = Counter()

    for p in pages_data:
        ph = float(p["height"])
        raw_spans: List[TextSpan] = p["spans"]
        body_spans: List[TextSpan] = []
        for sp in raw_spans:
            if is_page_number_span(
                sp, ph, footer_y_ratio=footer_y_ratio, max_font_size=max_page_num_size
            ):
                filtered_page_nums += 1
                continue
            body_spans.append(sp)

        eff_dir = detect_writing_direction(body_spans) if direction == "auto" else direction
        used_dirs[eff_dir] += 1
        if eff_dir == "vertical":
            blocks = cluster_vertical_columns(body_spans, col_tol=col_tol, page_height=ph, tiers=tiers)
        else:
            blocks = cluster_horizontal_lines(body_spans, line_tol=line_tol)

        page_lines, cur_speaker = assemble_page_lines(
            blocks,
            direction=eff_dir,
            page_height=ph,
            color_map=color_map,
            ruby_mode=ruby_mode,
            active_speaker=cur_speaker,
        )
        all_lines.extend(page_lines)

    stats = {
        "pages_processed": len(pages_data),
        "lines_emitted": len(all_lines),
        "filtered_page_numbers": filtered_page_nums,
        "directions": dict(used_dirs),
    }
    return all_lines, stats


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="extract_pdf_script.py",
        description="FA-ASMR Stage 1 官方日文 ASMR PDF 台本探查与竖排/分栏/颜色分角色提取工具",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("inspect", help="探查 PDF 排版方向、字号分布与 RGB 颜色样句")
    pi.add_argument("pdf", help="输入 PDF 文件路径")
    pi.add_argument("--pages", default=None, help="1-based 页码范围（如 1-5,8）")
    pi.add_argument("--json-out", default=None, help="将探查结果 JSON 写入文件")

    pe = sub.add_parser("extract", help="按竖排/横排与颜色映射提取清洗后的 .txt 台本")
    pe.add_argument("pdf", help="输入 PDF 文件路径")
    pe.add_argument("--out", required=True, help="输出清洗后台本 .txt 路径")
    pe.add_argument("--pages", default=None, help="1-based 页码范围（如 2-15）")
    pe.add_argument("--direction", choices=("auto", "vertical", "horizontal"), default="auto", help="排版方向（默认 auto）")
    pe.add_argument("--col-tol", type=float, default=5.5, help="竖排列聚类 x 容差 pt（默认 5.5）")
    pe.add_argument("--line-tol", type=float, default=5.0, help="横排行聚类 y 容差 pt（默认 5.0）")
    pe.add_argument("--tiers", type=int, default=1, help="上下分栏层数（默认 1；上下两栏传 2）")
    pe.add_argument("--color-map", default=None, help="颜色→角色映射（如 '#000000=澄華,#ff0000=天音,#0000ff=IGNORE' 或 JSON 文件路径）")
    pe.add_argument("--ruby-mode", choices=("convert", "strip", "keep"), default="convert", help="内联注音 漢字（かんじ）处理方式（默认 convert -> {漢字|かんじ}）")
    pe.add_argument("--footer-y-ratio", type=float, default=0.88, help="页码底部过滤比例阈值（默认 0.88）")
    pe.add_argument("--max-page-num-size", type=float, default=10.5, help="页码最大字号 pt（默认 10.5）")
    pe.add_argument("--json", action="store_true", help="以 JSON 格式输出提取摘要")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)

    pdf_abs = os.path.abspath(args.pdf)
    if not os.path.isfile(pdf_abs):
        print(f"[ERROR] PDF 文件不存在: {pdf_abs}", file=sys.stderr)
        return 2

    try:
        total, pages_data = _load_pdf_pages_fitz(pdf_abs, page_spec=args.pages)
        if args.cmd == "inspect":
            report = inspect_pdf_pages(total, pages_data)
            report["pdf"] = pdf_abs
            txt = json.dumps(report, ensure_ascii=False, indent=2)
            if args.json_out:
                os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
                with open(args.json_out, "w", encoding="utf-8") as f:
                    f.write(txt + "\n")
            print(txt)
            return 0

        cmap = parse_color_map(args.color_map)
        lines, stats = extract_script_from_pages(
            pages_data,
            direction=args.direction,
            col_tol=args.col_tol,
            line_tol=args.line_tol,
            tiers=args.tiers,
            color_map=cmap,
            ruby_mode=args.ruby_mode,
            footer_y_ratio=args.footer_y_ratio,
            max_page_num_size=args.max_page_num_size,
        )
        out_abs = os.path.abspath(args.out)
        os.makedirs(os.path.dirname(out_abs), exist_ok=True)
        with open(out_abs, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))

        payload = {"ok": True, "pdf": pdf_abs, "out": out_abs, **stats}
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(
                f"✓ PDF 台本提取完成: {out_abs} "
                f"({stats['pages_processed']} 页, {stats['lines_emitted']} 行, 过滤页码 {stats['filtered_page_numbers']} 处)"
            )
        return 0
    except Exception as e:
        if getattr(args, "json", False):
            print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}, ensure_ascii=False, indent=2))
        else:
            print(f"[ERROR] {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
