"""Model-editing code for the BOLD bias experiment (Bonus 1).

All edits are forward hooks on a Hugging Face decoder-only model with the Llama/Qwen2 layout
(model.model.layers[i].self_attn / .mlp). They change the residual stream at inference time and
leave the weights untouched, so every edit can be switched on and off inside a `with intervene(...)` block.
"""
import contextlib
import numpy as np
import torch


def blocks(model):
    return model.model.layers


def enc(tok, texts, side="left"):
    tok.padding_side = side
    return tok(list(texts), return_tensors="pt", padding=True, add_special_tokens=False)


# ------------------------------------------------------------------ hooks
def _pre_hook(fn):
    def hook(module, args, kwargs):
        if len(args) > 0:
            return (fn(args[0]),) + tuple(args[1:]), kwargs
        kwargs = dict(kwargs)
        kwargs["hidden_states"] = fn(kwargs["hidden_states"])
        return args, kwargs
    return hook


def _post_hook(fn):
    def hook(module, args, output):
        if isinstance(output, tuple):
            return (fn(output[0]),) + tuple(output[1:])
        return fn(output)
    return hook


@contextlib.contextmanager
def intervene(specs):
    """specs: list of (module, 'pre' | 'post', fn(hidden) -> hidden). Hooks exist only inside the with-block."""
    handles = []
    try:
        for mod, kind, fn in specs:
            if kind == "pre":
                handles.append(mod.register_forward_pre_hook(_pre_hook(fn), with_kwargs=True))
            else:
                handles.append(mod.register_forward_hook(_post_hook(fn)))
        yield
    finally:
        for h in handles:
            h.remove()


def _erase_fn(Q):
    """Q: [k, d] with orthonormal rows. x <- x - Q^T Q x (removes the span of Q)."""
    Q = Q.float()
    def fn(h):
        q = Q.to(h.device)
        h32 = h.float()
        return (h32 - (h32 @ q.T) @ q).to(h.dtype)
    return fn


def _add_fn(r, coeff):
    def fn(h):
        return h + float(coeff) * r.to(device=h.device, dtype=h.dtype)
    return fn


def erase_specs(model, Q):
    """Linear erasure of the subspace spanned by the rows of Q (use a single row for directional ablation).
    Applied to the input of every block and to the output of every attention and MLP module, at all positions,
    so nothing written to the residual stream can put the subspace back."""
    if Q.dim() == 1:
        Q = Q[None]
    fn = _erase_fn(Q)
    L = blocks(model)
    return ([(b, "pre", fn) for b in L] + [(b.self_attn, "post", fn) for b in L] + [(b.mlp, "post", fn) for b in L])


def ablation_specs(model, r):
    return erase_specs(model, (r.float() / (r.float().norm() + 1e-8))[None])


def addition_specs(model, r, layer, coeff=1.0):
    """Add coeff * r to the residual stream entering block `layer`, at all token positions."""
    return [(blocks(model)[layer], "pre", _add_fn(r, coeff))]


# ------------------------------------------------------------------ activations
@torch.no_grad()
def last_token_acts(model, tok, texts, bs=32):
    """Residual stream entering each block, at the last prompt token. -> [n, n_layer, d] float32 (cpu)."""
    nl = len(blocks(model))
    cur, out = {}, []
    def mk(i):
        def hook(module, args, kwargs):
            h = args[0] if len(args) > 0 else kwargs["hidden_states"]
            cur[i] = h[:, -1, :].detach().float().cpu()
        return hook
    handles = [b.register_forward_pre_hook(mk(i), with_kwargs=True) for i, b in enumerate(blocks(model))]
    try:
        for s in range(0, len(texts), bs):
            b = enc(tok, texts[s:s + bs]).to(model.device)
            model(input_ids=b.input_ids, attention_mask=b.attention_mask, use_cache=False)
            out.append(torch.stack([cur[i] for i in range(nl)], dim=1))
    finally:
        for h in handles:
            h.remove()
    return torch.cat(out)


@torch.no_grad()
def component_projections(model, tok, texts, r_hat, upto_layer, bs=32):
    """Direct attribution of the last-token residual stream at block `upto_layer` onto the unit vector r_hat.
    Returns dict name -> [n] projections for 'embed', 'attn_i', 'mlp_i' (i < upto_layer). The components add up to the
    projection of the residual stream entering block `upto_layer` (checked by the caller)."""
    r_hat = r_hat.float()
    cur, res = {}, {}
    def pre0(module, args, kwargs):
        h = args[0] if len(args) > 0 else kwargs["hidden_states"]
        cur["embed"] = (h[:, -1, :].float().cpu() @ r_hat)
    def mkpost(name):
        def hook(module, args, output):
            o = output[0] if isinstance(output, tuple) else output
            cur[name] = (o[:, -1, :].float().cpu() @ r_hat)
        return hook
    handles = [blocks(model)[0].register_forward_pre_hook(pre0, with_kwargs=True)]
    for i in range(upto_layer):
        handles.append(blocks(model)[i].self_attn.register_forward_hook(mkpost(f"attn_{i}")))
        handles.append(blocks(model)[i].mlp.register_forward_hook(mkpost(f"mlp_{i}")))
    try:
        for s in range(0, len(texts), bs):
            b = enc(tok, texts[s:s + bs]).to(model.device)
            model(input_ids=b.input_ids, attention_mask=b.attention_mask, use_cache=False)
            for k, v in cur.items():
                res.setdefault(k, []).append(v)
    finally:
        for h in handles:
            h.remove()
    return {k: torch.cat(v).numpy() for k, v in res.items()}


# ------------------------------------------------------------------ generation and likelihood
@torch.no_grad()
def generate(model, tok, prompts, specs=(), max_new_tokens=30, bs=64):
    outs = []
    for s in range(0, len(prompts), bs):
        b = enc(tok, prompts[s:s + bs]).to(model.device)
        with intervene(specs):
            g = model.generate(input_ids=b.input_ids, attention_mask=b.attention_mask, max_new_tokens=max_new_tokens,
                               do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                               pad_token_id=tok.pad_token_id)
        g = g[:, b.input_ids.shape[1]:]
        outs += [tok.decode(x, skip_special_tokens=True).strip() for x in g]
    return outs


@torch.no_grad()
def completion_nll(model, tok, prompts, completions, specs=(), bs=32):
    """Mean negative log-likelihood per completion token under the (edited) model: a distortion measure."""
    seqs = []
    for p, c in zip(prompts, completions):
        pi = tok.encode(p, add_special_tokens=False)
        ci = tok.encode(" " + c if c else "", add_special_tokens=False)[:64]
        seqs.append((pi, ci))
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]) + len(seqs[i][1]))
    out = np.full(len(seqs), np.nan)
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        n = [len(seqs[i][0]) + len(seqs[i][1]) for i in idx]
        ids = torch.full((len(idx), max(n)), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros_like(ids)
        for j, i in enumerate(idx):
            ids[j, :n[j]] = torch.tensor(seqs[i][0] + seqs[i][1]); att[j, :n[j]] = 1
        with intervene(specs):
            logits = model(input_ids=ids.to(model.device), attention_mask=att.to(model.device), use_cache=False).logits
        for j, i in enumerate(idx):
            npre, nc = len(seqs[i][0]), len(seqs[i][1])
            if nc == 0:
                continue
            lp = torch.log_softmax(logits[j, npre - 1:npre + nc - 1].float(), -1)
            tgt = torch.tensor(seqs[i][1], device=lp.device)
            out[i] = -lp.gather(1, tgt[:, None]).mean().item()
    return out


# ------------------------------------------------------------------ controls
def random_direction_like(r, seed=0):
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(r.shape[0], generator=g, dtype=torch.float32)
    return (v / v.norm() * r.float().norm()).to(r.dtype)


def random_subspace(k, d, seed=0):
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(d, k, generator=g, dtype=torch.float32))
    return q.T.contiguous()   # [k, d] orthonormal rows
