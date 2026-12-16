# -*- coding: utf-8 -*-
"""FA-ASMR V2 — 多人/乱序专用 Numba Viterbi 解码器（复用统一核心）。"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from fa_asmr.aligners.align_acoustic import FRAME_SEC
from fa_asmr.aligners.align_trellis import (
    _HAS_NUMBA,
    TokenSpan,
    _decode_and_group_spans,
    _viterbi_unified_nogil,
    _viterbi_unified_parallel,
)

# 兼容既有导出名（指向 align_trellis 中的统一 nogil 内核）
_viterbi_multispeaker_duration = _viterbi_unified_nogil


class MultiSpeakerCTCAligner:
    """多人/乱序专用对齐器（底层复用 align_trellis 统一 nogil Viterbi 内核）。"""

    def __init__(
        self,
        blank: int = 0,
        nasal_token_id: int = 4,
        subclause_blank_penalty: float = 0.0,
        subclause_blank_free_sec: float = 1.0,
        subclause_blank_max_tokens: int = 3,
        intra_blank_penalty: float = 0.10,
        min_phonemes_for_penalty: int = 2,
        frame_sec: float = FRAME_SEC,
        n_pure_continuation_penalty: float = 0.20,
        n_pure_continuation_lookahead_frames: int = 4,
        n_pure_continuation_drop_threshold: float = 1.0,
        n_pure_continuation_drop_ramp: float = 2.0,
        use_parallel: bool = False,
    ):
        self.blank = int(blank)
        self.use_parallel = bool(use_parallel)
        self.frame_sec = float(frame_sec)
        self.nasal_token_id = int(nasal_token_id)
        self.intra_blank_penalty = float(intra_blank_penalty)
        self.min_phonemes_for_penalty = int(min_phonemes_for_penalty)
        self.subclause_blank_penalty = float(subclause_blank_penalty)
        self.subclause_blank_free_sec = float(subclause_blank_free_sec)
        self.subclause_blank_max_tokens = int(subclause_blank_max_tokens)
        self.subclause_blank_free_frames = (
            int(round(self.subclause_blank_free_sec / self.frame_sec))
            if self.subclause_blank_free_sec > 0
            else 0
        )
        self.n_pure_continuation_penalty = float(n_pure_continuation_penalty)
        self.n_pure_continuation_lookahead_frames = int(n_pure_continuation_lookahead_frames)
        self.n_pure_continuation_drop_threshold = float(n_pure_continuation_drop_threshold)
        self.n_pure_continuation_drop_ramp = float(n_pure_continuation_drop_ramp)
        self._last_path: Optional[np.ndarray] = None
        self._last_viterbi_score: float = 0.0
        self._last_hit_mask: Optional[np.ndarray] = None
        self._last_chosen_alts: List[Dict[str, Any]] = []

    def __call__(
        self,
        emission: Any,
        targets: List[List[int]],
        blank_punct_mask: Optional[Any] = None,
        speech_frame_mask: Optional[Any] = None,
        line_group: Optional[Any] = None,
        head_token_silence_end: Optional[Any] = None,
        head_token_silence_penalty: Optional[Any] = None,
        head_standalone_n_flag: Optional[Any] = None,
        ono_token_mask: Optional[Any] = None,
        ono_score_scale: float = 1.0,
        filler_blank_mask: Optional[Any] = None,
        filler_frame_logp: Optional[Any] = None,
        skip_prev_state: Optional[Any] = None,
        skip_penalty: Optional[Any] = None,
        min_blank_sep_frames: Optional[Any] = None,
        sep_phoneme_id: Optional[Any] = None,
        phone_continuing_mask: Optional[Any] = None,
        blank_sep_penalty: float = 0.0,
        alt_branches: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> List[List[TokenSpan]]:
        chosen_alts: List[Dict[str, Any]] = []
        _decoder_fn = _viterbi_multispeaker_duration
        if self.use_parallel:
            _n_frames = int(emission.shape[0]) if hasattr(emission, "shape") else 0
            _n_toks = sum(len(line) for line in targets)
            if _n_frames >= 4000 and _n_toks >= 300:
                _decoder_fn = _viterbi_unified_parallel
        grouped_spans, path_copy, final_score, hit_mask = _decode_and_group_spans(
            decoder=_decoder_fn,
            emission=emission,
            targets=targets,
            blank=self.blank,
            nasal_token_id=self.nasal_token_id,
            intra_blank_penalty=self.intra_blank_penalty,
            min_phonemes_for_penalty=self.min_phonemes_for_penalty,
            subclause_blank_penalty=self.subclause_blank_penalty,
            subclause_blank_free_frames=self.subclause_blank_free_frames,
            subclause_blank_max_tokens=None,
            disable_subclause_lt3=False,
            n_pure_continuation_penalty=self.n_pure_continuation_penalty,
            n_pure_continuation_lookahead_frames=self.n_pure_continuation_lookahead_frames,
            n_pure_continuation_drop_threshold=self.n_pure_continuation_drop_threshold,
            n_pure_continuation_drop_ramp=self.n_pure_continuation_drop_ramp,
            blank_punct_mask=blank_punct_mask,
            speech_frame_mask=speech_frame_mask,
            line_group=line_group,
            head_token_silence_end=head_token_silence_end,
            head_token_silence_penalty=head_token_silence_penalty,
            head_standalone_n_flag=head_standalone_n_flag,
            ono_token_mask=ono_token_mask,
            ono_score_scale=ono_score_scale,
            filler_blank_mask=filler_blank_mask,
            filler_frame_logp=filler_frame_logp,
            skip_prev_state=skip_prev_state,
            skip_penalty=skip_penalty,
            min_blank_sep_frames=min_blank_sep_frames,
            sep_phoneme_id=sep_phoneme_id,
            phone_continuing_mask=phone_continuing_mask,
            blank_sep_penalty=blank_sep_penalty,
            alt_branches=alt_branches,
            chosen_alts_out=chosen_alts,
            validate_head_shapes=False,
        )
        self._last_path = path_copy
        self._last_viterbi_score = final_score
        self._last_hit_mask = hit_mask
        self._last_chosen_alts = chosen_alts
        return grouped_spans
