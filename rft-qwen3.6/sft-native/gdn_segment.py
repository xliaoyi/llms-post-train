"""Run the gated delta rule (Qwen3.5/3.6 linear attention) in sequence segments.

Each segment is one call of the same chunked kernel with the previous segment's final recurrent
state (fp32) as its initial state, and is checkpointed, so backward holds the kernel's
intermediates for one segment at a time instead of the whole sequence. The recurrence is the
same; segment boundaries fall on multiples of the 64-token kernel chunk."""
import torch
from torch.utils.checkpoint import checkpoint


def make_segmented(orig, seg):
    assert seg % 64 == 0

    def fn(query, key, value, g, beta, initial_state=None, output_final_state=False,
           use_qk_l2norm_in_kernel=False, cu_seqlens=None, **kw):
        T = query.shape[1]
        if T <= seg or cu_seqlens is not None:
            return orig(query, key, value, g=g, beta=beta, initial_state=initial_state,
                        output_final_state=output_final_state,
                        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, cu_seqlens=cu_seqlens, **kw)

        def one(q, k, v, gg, bb, st):
            o, s = orig(q, k, v, g=gg, beta=bb, initial_state=st, output_final_state=True,
                        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kw)
            return o, s
        outs, state = [], initial_state
        for s0 in range(0, T, seg):
            sl = slice(s0, s0 + seg)
            args = (query[:, sl], key[:, sl], value[:, sl], g[:, sl], beta[:, sl], state)
            if torch.is_grad_enabled():
                o, state = checkpoint(one, *args, use_reentrant=False)
            else:
                o, state = one(*args)
            outs.append(o)
        return torch.cat(outs, 1), (state if output_final_state else None)
    return fn


def patch(seg, log=print):
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as m
    orig = m.torch_chunk_gated_delta_rule
    m.torch_chunk_gated_delta_rule = make_segmented(orig, seg)
    log(f"gated delta rule: segments of {seg} tokens")
