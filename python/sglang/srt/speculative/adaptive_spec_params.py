"""Adaptive speculative decoding parameters.

Adjusts speculative_num_steps at runtime based on observed acceptance lengths.
"""

from __future__ import annotations

import bisect
import json
import logging
import math
from functools import cached_property
from typing import TYPE_CHECKING

from sglang.srt.arg_groups.model_override_base import resolved_view, resolving_view
from sglang.srt.runtime_context import attn_dp_enabled_of
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import log_info_on_rank0

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)

DEFAULT_ADAPTIVE_CONFIG: dict[str, dict] = {
    "1": {
        "candidate_steps": [1, 3, 5, 7],
        "up_hysteresis": 0.0,
        "down_hysteresis": -0.25,
        "ceiling_coeff": 0,
        "tail_weight": 0.0,
        "warmup_batches": 10,
        "update_interval": 5,
    },
    "8": {
        "candidate_steps": [0, 1, 3],
        "up_hysteresis": 0.0,
        "down_hysteresis": -0.25,
        "ceiling_coeff": 0,
        "tail_weight": 0.0,
        "warmup_batches": 10,
        "update_interval": 5,
    },
    "32": {
        "candidate_steps": [0, 1],
        "up_hysteresis": 0.0,
        "down_hysteresis": 0.0,
        "ceiling_coeff": 0,
        "tail_weight": 0.5,
        "warmup_batches": 10,
        "update_interval": 5,
        "down_update_interval": 2,
        "initial_steps": 0,
        "zero_probe_initial_backoff": 8,
        "tail_waste_cooldown_updates": 2,
    },
    "64": {
        "candidate_steps": [0],
        "up_hysteresis": 0.0,
        "down_hysteresis": 0.0,
        "ceiling_coeff": 0,
    },
}


def adaptive_unsupported_reason(server_args: ServerArgs) -> str | None:
    """Return why adaptive spec cannot run under the given server args, or None if supported."""

    cfg = resolving_view(server_args)

    if cfg.speculative_algorithm not in ("EAGLE", "EAGLE3"):
        return (
            f"speculative_algorithm={cfg.speculative_algorithm} "
            "(only EAGLE/EAGLE3 are supported)"
        )
    platform_worker_cls = SpeculativeAlgorithm.from_string(
        cfg.speculative_algorithm
    ).get_platform_worker_cls()
    if platform_worker_cls is not None:
        return (
            f"the platform serves {cfg.speculative_algorithm} with "
            f"{platform_worker_cls.__name__} (only the built-in worker "
            "implements adaptive)"
        )
    if cfg.speculative_eagle_topk is not None and cfg.speculative_eagle_topk != 1:
        return (
            f"speculative_eagle_topk={cfg.speculative_eagle_topk} "
            "(only topk=1 is supported)"
        )
    if attn_dp_enabled_of(resolved_view(server_args)):
        return (
            "attention DP is not supported "
            "(adaptive tier decisions are not synchronized across DP ranks)"
        )
    if resolved_view(server_args).enable_multi_layer_eagle:
        return (
            "enable_multi_layer_eagle=True is not supported "
            "(MultiLayerEagleWorkerV2 does not implement adaptive)"
        )
    if cfg.enable_two_batch_overlap:
        return (
            "enable_two_batch_overlap=True is not supported "
            "(adaptive state swap would discard the TboAttnBackend wrapper)"
        )
    return None


def _load_adaptive_config(
    cfg_path: str | None,
) -> tuple[dict, dict[int, dict]]:
    """Load and validate adaptive config.

    Uses ``DEFAULT_ADAPTIVE_CONFIG`` when *cfg_path* is ``None``.
    """
    if cfg_path is not None:
        with open(cfg_path) as f:
            cfg = json.load(f)
    else:
        cfg = DEFAULT_ADAPTIVE_CONFIG

    bs_entries: dict[int, dict] = {}
    for key, entry in cfg.items():
        if not key.isdigit():
            continue

        steps = entry.get("candidate_steps")
        if (
            not isinstance(steps, list)
            or not steps
            or not all(isinstance(s, int) and s >= 0 for s in steps)
        ):
            raise ValueError(
                f"BS {key}: candidate_steps must be a list of non-negative ints, "
                f"got {steps!r}"
            )
        bs_entries[int(key)] = entry

    if not bs_entries:
        raise ValueError(
            "speculative_adaptive_config must contain at least one integer-string "
            'BS key, e.g. {"1": {"candidate_steps": [1,3,7]}}. '
            f"Got keys: {list(cfg.keys())}"
        )
    return cfg, bs_entries


def resolve_candidate_steps_from_config(
    cfg_path: str | None = None,
) -> list[int]:
    """Union of every BS slot's candidate steps; sizes the runtime buffers."""
    _, bs_entries = _load_adaptive_config(cfg_path)
    all_steps: set[int] = set()
    for entry in bs_entries.values():
        all_steps.update(entry["candidate_steps"])
    return sorted(all_steps)


class AdaptiveStepSlot:
    """Tracks acceptance rate via EMA and adapts num_steps accordingly.

    The core idea: if drafts are consistently accepted, try more steps;
    if drafts are consistently rejected early, reduce steps to avoid waste.

    Formula: target_steps = clamp(round(ema_accept_len) + 1, min_steps, max_steps)
    - Probes one step beyond observed acceptance
    - EMA smoothing prevents oscillation
    - Only updates every `update_interval` batches for stability
    - num_steps can be selected from different candidate sets on different batch_sizes
    """

    def __init__(self, initial_steps: int, cfg: dict):
        candidates = sorted(set(cfg["candidate_steps"]))
        assert len(candidates) >= 1, "candidate_steps must have at least 1 value"
        self.candidate_steps = candidates

        self.ema_alpha = cfg.get("ema_alpha", 0.3)
        self.update_interval = cfg.get("update_interval", 5)
        self.down_update_interval = cfg.get(
            "down_update_interval", self.update_interval
        )
        self.warmup_batches = cfg.get("warmup_batches", 10)
        self.down_hysteresis = cfg.get("down_hysteresis", -0.25)
        self.up_hysteresis = cfg.get("up_hysteresis", 0.0)
        self.ceiling_coeff = cfg.get("ceiling_coeff", 0)
        self.tail_weight = float(cfg.get("tail_weight", 0.0))
        self.zero_externality_threshold = float(
            cfg.get("zero_externality_threshold", 0.4)
        )
        self._zero_probe_initial_backoff = int(
            cfg.get("zero_probe_initial_backoff", 4)
        )
        self._tail_waste_cooldown_updates = int(
            cfg.get("tail_waste_cooldown_updates", 0)
        )
        self._upshift_cooldown_remaining = 0
        self._last_high_tail_waste = False

        slot_initial = cfg.get("initial_steps", initial_steps)
        if slot_initial in self.candidate_steps:
            self.current_steps = slot_initial
        else:
            self.current_steps = self.candidate_steps[len(self.candidate_steps) // 2]

        # Initialize EMA at current steps - 1 (neutral starting point)
        self.ema_accept_len = float(self.current_steps - 1)
        self._batch_count = 0
        self._zero_probe_backoff = self._zero_probe_initial_backoff
        self._zero_batches_waited = 0
        self._probed_from_zero = False

    def _effective_accept_len(self, num_correct_drafts_per_req: list[int]) -> float:
        """Distribution-aware acceptance score that penalizes mixed-workload tail regressions."""
        n = len(num_correct_drafts_per_req)
        batch_avg = sum(num_correct_drafts_per_req) / n
        if self.tail_weight <= 0.0 or n < 2:
            return batch_avg
        ordered = sorted(num_correct_drafts_per_req)
        p25 = float(ordered[max(0, (n - 1) // 4)])
        zero_frac = sum(1 for v in ordered if v == 0) / n
        self._last_high_tail_waste = zero_frac >= self.zero_externality_threshold
        eff = (1.0 - self.tail_weight) * batch_avg + self.tail_weight * p25
        if self._last_high_tail_waste:
            eff = min(eff, p25)
        return eff

    def update(self, num_correct_drafts_per_req: list[int]) -> bool:
        """Update EMA with observed accept lengths. Returns True if params changed.

        Args:
            num_correct_drafts_per_req: Per-request accepted draft token counts from last verify.
        """
        if not num_correct_drafts_per_req:
            return False

        if self.current_steps > 0:
            eff_accept = self._effective_accept_len(num_correct_drafts_per_req)
            self.ema_accept_len = (
                1 - self.ema_alpha
            ) * self.ema_accept_len + self.ema_alpha * eff_accept
        else:
            self._zero_batches_waited += 1

        self._batch_count += 1
        if self._batch_count <= self.warmup_batches:
            return False

        since_warmup = self._batch_count - self.warmup_batches
        on_full_tick = since_warmup % self.update_interval == 0
        on_down_tick = (
            self.current_steps > 0
            and since_warmup % self.down_update_interval == 0
        )
        if not (on_full_tick or on_down_tick):
            return False

        return self._recompute_params(allow_step_up=on_full_tick)

    def _recompute_params(self, allow_step_up: bool = True) -> bool:
        """Recompute steps from EMA. Returns True if params changed."""
        old_steps = self.current_steps
        current_idx = self.candidate_steps.index(old_steps)
        old_idx = current_idx

        # Probe the smallest positive step after a zero-step nospec interval,
        # with exponential backoff if previous probes immediately failed.
        if old_steps == 0:
            required_wait = self.update_interval * self._zero_probe_backoff
            if self._zero_batches_waited < required_wait:
                return False
            self._zero_batches_waited = 0
            current_idx = min(current_idx + 1, len(self.candidate_steps) - 1)
            target = self.candidate_steps[current_idx]
            if target > 0:
                self._probed_from_zero = True
                # Start slightly above the drop threshold (0.5 for target=1) so a healthy
                # probe is not immediately evicted on its first EMA update.
                if self.ema_accept_len < target - 0.4:
                    self.ema_accept_len = float(target) - 0.4
            return self._apply_target_steps(old_steps, target)

        # TODO: Consider limiting step changes to avoid overshooting.
        while current_idx > 0:
            prev_step = self.candidate_steps[current_idx - 1]
            # A zero-step candidate disables drafting. Treat zero accepted drafts
            # as low enough to reach it when it is the floor candidate.
            drop_threshold = 0.5 if prev_step == 0 else prev_step - 0.5
            drop_threshold += self.down_hysteresis
            if self.ema_accept_len <= drop_threshold:
                current_idx -= 1
            else:
                break

        moved_down = current_idx < old_idx
        if moved_down and self._last_high_tail_waste and self._tail_waste_cooldown_updates > 0:
            self._upshift_cooldown_remaining = self._tail_waste_cooldown_updates
        elif not moved_down and allow_step_up:
            if self._upshift_cooldown_remaining > 0:
                self._upshift_cooldown_remaining -= 1
            else:
                while current_idx < len(self.candidate_steps) - 1:
                    current_step = self.candidate_steps[current_idx]
                    rise_threshold = current_step - 0.5 + self.up_hysteresis
                    if self.ema_accept_len > rise_threshold:
                        current_idx += 1
                    else:
                        break

        target = self.candidate_steps[current_idx]
        # EMA ceiling: only caps downward — never blocks step-ups, so the
        # system can explore higher steps and let the EMA catch up.
        if self.ceiling_coeff > 0:
            ceiling = max(1, math.ceil(self.ema_accept_len * self.ceiling_coeff))
            if target > ceiling and target <= old_steps:
                while current_idx > 0 and self.candidate_steps[current_idx] > ceiling:
                    current_idx -= 1
                target = self.candidate_steps[current_idx]

        return self._apply_target_steps(old_steps, target)

    def _apply_target_steps(self, old_steps: int, target: int) -> bool:
        if target != old_steps:
            if target == 0 and self._probed_from_zero:
                self._zero_probe_backoff = min(self._zero_probe_backoff * 2, 32)
                self._probed_from_zero = False
            elif target > 0 and old_steps > 0:
                self._zero_probe_backoff = self._zero_probe_initial_backoff
                self._probed_from_zero = False
            if target == 0:
                self._zero_batches_waited = 0
            self.current_steps = target
            log_info_on_rank0(
                logger,
                f"Adaptive spec params updated: steps {old_steps} -> {target} "
                f"(ema_accept_len={self.ema_accept_len:.2f})",
            )
            return True
        if old_steps > 0 and self._probed_from_zero:
            self._zero_probe_backoff = 1
            self._probed_from_zero = False
        return False


class AdaptiveSpeculativeParams:
    """Routes ``(batch_size, total_ctx_tokens)`` to the correct per-load slot.

    A slot is a per-load configuration of adaptive step selection.
    """

    def __init__(
        self,
        initial_steps: int,
        cfg_path: str | None = None,
    ):
        cfg, bs_entries = _load_adaptive_config(cfg_path)
        self._bs_list: list[int] = sorted(bs_entries)
        self._slots: dict[int, AdaptiveStepSlot] = {}
        self._cuda_graph_bs: list[int] | None = None
        self._ctx_threshold: int = int(cfg.get("ctx_threshold", 8192))
        self._ctx_tokens_per_bs_equiv: int = int(
            cfg.get("ctx_tokens_per_bs_equiv", 8192)
        )
        self._last_total_ctx_tokens: int = 0

        for bs, entry in sorted(bs_entries.items()):
            self._slots[bs] = AdaptiveStepSlot(
                initial_steps=initial_steps,
                cfg={**cfg, **entry},
            )

        first_slot = self._slots[self._bs_list[0]]
        log_info_on_rank0(
            logger,
            f"AdaptiveSpeculativeParams initialized: "
            f"steps={first_slot.current_steps}, "
            f"candidate_steps={first_slot.candidate_steps}",
        )

    @cached_property
    def candidate_steps(self) -> list[int]:
        """Union of all BS slots' candidate steps."""
        return sorted({s for p in self._slots.values() for s in p.candidate_steps})

    def set_cuda_graph_bs(self, cuda_graph_bs: list[int] | None) -> None:
        self._cuda_graph_bs = sorted(cuda_graph_bs) if cuda_graph_bs else None

    def get_steps_for_batch(
        self, batch_size: int, total_ctx_tokens: int = 0
    ) -> int:
        self._last_total_ctx_tokens = total_ctx_tokens
        return self._route(batch_size, total_ctx_tokens=total_ctx_tokens).current_steps

    def on_verify_complete(
        self,
        num_correct_drafts_per_req: list[int],
        batch_size: int,
        total_ctx_tokens: int | None = None,
    ) -> int | None:
        """Feed verify results to the matching load slot's EMA.

        Returns the new step if a switch is warranted, else ``None``.
        """
        ctx = (
            self._last_total_ctx_tokens
            if total_ctx_tokens is None
            else total_ctx_tokens
        )
        params = self._route(batch_size, total_ctx_tokens=ctx)
        if params.update(num_correct_drafts_per_req):
            return params.current_steps
        return None

    def cuda_graph_bs_for_step(self, step: int) -> list[int] | None:
        """Return cuda_graph_bs values that can reach *step* at runtime.

        Returns ``None`` when CUDA graphs are disabled (``set_cuda_graph_bs``
        was never called or was called with ``None``).
        """
        if self._cuda_graph_bs is None:
            return None
        # Any batch size can tighten downward into a higher-BS slot under long context,
        # so steps belonging to higher-BS slots (e.g. 0, 1) must be capturable at smaller BS too.
        return [
            v
            for v in self._cuda_graph_bs
            if any(
                step in self._slots[bs].candidate_steps
                for bs in self._bs_list
                if bs >= self._find_closest_bs(v)
            )
        ]

    def _route(
        self, batch_size: int, total_ctx_tokens: int = 0
    ) -> AdaptiveStepSlot:
        """Map ``(batch_size, total_ctx_tokens)`` → effective load → closest slot."""
        padded_bs = self._pad_to_cuda_graph_bs(batch_size)
        eff_bs = padded_bs
        if (
            total_ctx_tokens > 0
            and batch_size > 0
            and self._ctx_tokens_per_bs_equiv > 0
        ):
            mean_ctx = total_ctx_tokens / batch_size
            if mean_ctx > self._ctx_threshold:
                eff_bs = padded_bs + int(
                    total_ctx_tokens // self._ctx_tokens_per_bs_equiv
                )
        return self._slots[self._find_closest_bs(eff_bs)]

    def _pad_to_cuda_graph_bs(self, batch_size: int) -> int:
        if self._cuda_graph_bs is None:
            return batch_size
        idx = bisect.bisect_left(self._cuda_graph_bs, batch_size)
        return (
            self._cuda_graph_bs[idx] if idx < len(self._cuda_graph_bs) else batch_size
        )

    def _find_closest_bs(self, target: int) -> int:
        idx = bisect.bisect_right(self._bs_list, target) - 1
        return self._bs_list[max(0, idx)]
