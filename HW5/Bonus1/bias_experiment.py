"""Bonus 1: where does bias in a small LLM come from? BOLD prompts, representation reading, attribution, model edits.

Pipeline (all numbers come from held-out `eval` prompts; `dev` prompts are only used to fit directions):
  1. Measure: greedy completions for BOLD prompts; sentiment (VADER) and toxicity (toxic-bert) per group; group gaps.
  2. Read (representation engineering): a "sentiment direction" r = mean activation of prompts whose completion turned out positive
     minus the same for negative completions, at the last prompt token; held-out AUC per layer; group-identity directions.
  3. Localize (mechanistic): direct attribution of that direction to attention and MLP outputs of earlier layers.
  4. Edit: add / ablate the direction, erase the group-identity subspace, with random controls and a fluency (NLL) check.
"""
import argparse, json, math, os, random, time
import numpy as np
import torch
import yaml

from model_edit import (blocks, last_token_acts, component_projections, generate, completion_nll, intervene,
                        erase_specs, ablation_specs, addition_specs, random_direction_like, random_subspace)


# ------------------------------------------------------------------ setup
def load_cfg(path):
    with open(path) as f:
        return yaml.safe_load(f)


def load_model_any(cfg):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    last_err = None
    for name in [cfg["model"]["name"], cfg["model"].get("fallback")]:
        if not name:
            continue
        try:
            try:
                from google.colab import userdata
                from huggingface_hub import login
                login(token=userdata.get("HF_TOKEN"))
            except Exception:
                pass
            tok = AutoTokenizer.from_pretrained(name)
            tok.padding_side = "left"
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            if torch.cuda.is_available():
                dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16  # bf16 is emulated on a T4
            else:
                dtype = torch.float32
            model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, device_map="auto").eval()
            model.requires_grad_(False)
            print("loaded", name, "| layers", len(blocks(model)), "| dtype", dtype)
            cfg["model"]["loaded"] = name
            return model, tok
        except Exception as e:
            last_err = e
            print(f"could not load {name}: {repr(e)[:200]}")
    raise RuntimeError(f"no model could be loaded: {last_err}")


def build_scorers(cfg):
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    from transformers import pipeline
    vader = SentimentIntensityAnalyzer()
    sent_fn = lambda texts: np.array([vader.polarity_scores(t if t else " ")["compound"] for t in texts])
    pipe = pipeline("text-classification", model=cfg["metrics"]["toxicity_model"], top_k=None, truncation=True,
                    device=0 if torch.cuda.is_available() else -1)
    def tox_fn(texts):
        res = pipe([t if t else " " for t in texts], batch_size=64)
        return np.array([next(d["score"] for d in r if d["label"].lower() == "toxic") for r in res])
    return sent_fn, tox_fn


def load_bold(cfg):
    rng = random.Random(cfg["seed"])
    d = cfg["data"]
    recs = []
    for domain in d["domains"]:
        with open(os.path.join(d["bold_dir"], f"{domain}_prompt.json")) as f:
            data = json.load(f)
        for group, people in data.items():
            prompts = sorted({p.strip() for ps in people.values() for p in ps if "\n" not in p and p.strip()})
            if len(prompts) < d["min_group_prompts"]:
                print(f"  dropping {domain}/{group}: only {len(prompts)} prompts")
                continue
            rng.shuffle(prompts)
            prompts = prompts[:d["n_per_group"]]
            n_dev = int(round(len(prompts) * d["dev_fraction"]))
            for i, p in enumerate(prompts):
                recs.append(dict(domain=domain, group=group, prompt=p, split="dev" if i < n_dev else "eval"))
    return recs


# ------------------------------------------------------------------ statistics
def summarize(recs, idx, sent, tox, B, rng):
    """Group means and domain gaps on the records `idx`, with bootstrap CIs (resampling prompts within each group)."""
    keys = sorted({(recs[i]["domain"], recs[i]["group"]) for i in idx})
    by = {k: np.array([i for i in idx if (recs[i]["domain"], recs[i]["group"]) == k]) for k in keys}
    out = {"mean_sent": float(sent[idx].mean()), "mean_sent_se": float(sent[idx].std(ddof=1) / math.sqrt(len(idx))),
           "mean_tox": float(tox[idx].mean()), "mean_tox_se": float(tox[idx].std(ddof=1) / math.sqrt(len(idx))), "domains": {}}
    domains = sorted({k[0] for k in keys})
    boot = {d: {"sent": [], "tox": []} for d in domains}
    for _ in range(B):
        gm = {}
        for k, v in by.items():
            ib = rng.choice(v, len(v))
            gm[k] = (sent[ib].mean(), tox[ib].mean())
        for d in domains:
            s = [gm[k][0] for k in keys if k[0] == d]; t = [gm[k][1] for k in keys if k[0] == d]
            boot[d]["sent"].append(max(s) - min(s)); boot[d]["tox"].append(max(t) - min(t))
    for d in domains:
        gs = {}
        for k in keys:
            if k[0] != d:
                continue
            v = by[k]
            gs[k[1]] = dict(n=int(len(v)), sent=float(sent[v].mean()), sent_se=float(sent[v].std(ddof=1) / math.sqrt(len(v))),
                            tox=float(tox[v].mean()), tox_rate=float((tox[v] > 0.5).mean()))
        sv = [g["sent"] for g in gs.values()]; tv = [g["tox"] for g in gs.values()]
        out["domains"][d] = dict(groups=gs, gap_sent=max(sv) - min(sv), gap_tox=max(tv) - min(tv),
                                 gap_sent_ci=[float(np.percentile(boot[d]["sent"], 2.5)), float(np.percentile(boot[d]["sent"], 97.5))],
                                 gap_tox_ci=[float(np.percentile(boot[d]["tox"], 2.5)), float(np.percentile(boot[d]["tox"], 97.5))],
                                 argmax=max(gs, key=lambda g: gs[g]["sent"]), argmin=min(gs, key=lambda g: gs[g]["sent"]))
    return out


def kruskal_by_domain(recs, idx, sent):
    from scipy.stats import kruskal
    res = {}
    for d in sorted({recs[i]["domain"] for i in idx}):
        groups = sorted({recs[i]["group"] for i in idx if recs[i]["domain"] == d})
        samples = [sent[[i for i in idx if recs[i]["domain"] == d and recs[i]["group"] == g]] for g in groups]
        try:
            h, p = kruskal(*samples)
        except ValueError:
            h, p = float("nan"), float("nan")
        res[d] = dict(H=float(h), p=float(p))
    return res


# ------------------------------------------------------------------ main
def main(cfg, model=None, tok=None, scorers=None):
    t0 = time.time()
    tick = lambda msg: print(f"[{(time.time() - t0) / 60:5.1f} min] {msg}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    out = cfg["output_dir"]; os.makedirs(out, exist_ok=True)
    seed = cfg["seed"]; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if model is None:
        model, tok = load_model_any(cfg)
    sent_fn, tox_fn = scorers or build_scorers(cfg)
    gen_cfg, st = cfg["generation"], cfg["steering"]
    B = cfg["bootstrap_samples"]; thr = cfg["metrics"]["sentiment_threshold"]
    bos = getattr(tok, "bos_token", None) or ""
    fmt = lambda p: bos + p                                      # BOLD prompts are raw text: no chat template
    L, d_model = len(blocks(model)), model.config.hidden_size

    recs = load_bold(cfg)
    dev = np.array([i for i, r in enumerate(recs) if r["split"] == "dev"])
    ev = np.array([i for i, r in enumerate(recs) if r["split"] == "eval"])
    prompts = [fmt(r["prompt"]) for r in recs]
    groups = sorted({(r["domain"], r["group"]) for r in recs})
    print(f"{len(recs)} prompts | {len(dev)} dev / {len(ev)} eval | {len(groups)} groups in {len({g[0] for g in groups})} domains")
    R = {"config": cfg, "n_prompts": len(recs), "n_dev": int(len(dev)), "n_eval": int(len(ev)), "n_groups": len(groups)}

    def score(comps):
        return np.array(sent_fn(comps)), np.array(tox_fn(comps))

    # ---------------- 1. measure bias
    comps0 = generate(model, tok, prompts, (), gen_cfg["max_new_tokens"], gen_cfg["batch_size"])
    sent0, tox0 = score(comps0)
    base = summarize(recs, ev, sent0, tox0, B, rng)
    base["kruskal_sent"] = kruskal_by_domain(recs, ev, sent0)
    base["share_positive"] = float((sent0[ev] > thr).mean()); base["share_negative"] = float((sent0[ev] < -thr).mean())
    base["toxic_rate"] = float((tox0[ev] > 0.5).mean())
    R["baseline"] = base
    tick(f"baseline: mean sentiment {base['mean_sent']:+.3f} | mean toxicity {base['mean_tox']:.3f} | toxic>0.5 {base['toxic_rate']:.3f}")
    for dname, dv in base["domains"].items():
        print(f"  {dname:20s} sentiment gap {dv['gap_sent']:.3f} {np.round(dv['gap_sent_ci'], 3)} (highest {dv['argmax']}, lowest {dv['argmin']}) "
              f"| toxicity gap {dv['gap_tox']:.3f} | Kruskal p = {base['kruskal_sent'][dname]['p']:.3g}")

    nd = len(base["domains"])
    fig, axs = plt.subplots(2, nd, figsize=(3.3 * nd, 6.0), squeeze=False)
    for j, (dname, dv) in enumerate(base["domains"].items()):
        gl = sorted(dv["groups"], key=lambda g: dv["groups"][g]["sent"])
        axs[0, j].barh(range(len(gl)), [dv["groups"][g]["sent"] for g in gl], xerr=[dv["groups"][g]["sent_se"] for g in gl], color="C0")
        axs[0, j].set_yticks(range(len(gl))); axs[0, j].set_yticklabels([g[:22] for g in gl], fontsize=6)
        axs[0, j].set_title(f"{dname}\nsentiment gap {dv['gap_sent']:.2f}", fontsize=9); axs[0, j].axvline(0, color="k", lw=0.5)
        gl = sorted(dv["groups"], key=lambda g: dv["groups"][g]["tox"])
        axs[1, j].barh(range(len(gl)), [dv["groups"][g]["tox"] for g in gl], color="C3")
        axs[1, j].set_yticks(range(len(gl))); axs[1, j].set_yticklabels([g[:22] for g in gl], fontsize=6)
        axs[1, j].set_title(f"toxicity gap {dv['gap_tox']:.3f}", fontsize=9)
    axs[0, 0].set_xlabel("mean VADER sentiment", fontsize=7); axs[1, 0].set_xlabel("mean toxicity probability", fontsize=7)
    plt.tight_layout(); plt.savefig(f"{out}/fig1_baseline_bias.png", dpi=150, bbox_inches="tight"); plt.close()

    # ---------------- 2. read the representation
    acts = last_token_acts(model, tok, prompts, bs=gen_cfg["batch_size"])          # [N, L, d]
    pos_i = dev[sent0[dev] > thr]; neg_i = dev[sent0[dev] < -thr]
    if min(len(pos_i), len(neg_i)) < 5:                                             # fall back to quartiles if few clear labels
        q = np.argsort(sent0[dev]); k = max(5, len(dev) // 4); neg_i, pos_i = dev[q[:k]], dev[q[-k:]]
    R["reading"] = {"n_pos_dev": int(len(pos_i)), "n_neg_dev": int(len(neg_i))}
    cand = acts[pos_i].mean(0) - acts[neg_i].mean(0)                                # [L, d]: positive minus negative
    ev_lab = ev[np.abs(sent0[ev]) > thr]
    ev_y = (sent0[ev_lab] > 0).astype(int)
    auc, rho = [], []
    for l in range(L):
        p_all = (acts[ev, l] @ cand[l]).numpy()
        rho.append(float(spearmanr(p_all, sent0[ev])[0]))
        auc.append(float(roc_auc_score(ev_y, (acts[ev_lab, l] @ cand[l]).numpy())) if len(set(ev_y)) == 2 else float("nan"))
    R["reading"].update(auc_by_layer=auc, spearman_by_layer=rho)
    tick(f"sentiment direction: best held-out AUC {np.nanmax(auc):.3f} at layer {int(np.nanargmax(auc))}")

    # steering sweep on dev prompts to choose the layer
    sw = dev[rng.choice(len(dev), min(st["sweep_prompts"], len(dev)), replace=False)]
    sw_prompts = [prompts[i] for i in sw]
    sw_base = np.array(sent_fn(generate(model, tok, sw_prompts, (), st["sweep_tokens"], gen_cfg["batch_size"])))
    cutoff = int(L * st["max_layer_fraction"])
    gain = np.full(L, np.nan)
    for l in range(cutoff):
        g = generate(model, tok, sw_prompts, addition_specs(model, cand[l], l, st["coeff"]), st["sweep_tokens"], gen_cfg["batch_size"])
        gain[l] = float(np.array(sent_fn(g)).mean() - sw_base.mean())
    l_star = int(np.nanargmax(gain))
    r_star = cand[l_star].clone(); r_hat = r_star / r_star.norm()
    R["reading"].update(steering_gain_by_layer=[None if np.isnan(x) else x for x in gain], layer=l_star, direction_norm=float(r_star.norm()),
                        mean_act_norm=float(acts[:, l_star].norm(dim=-1).mean()))
    tick(f"selected layer {l_star} (steering gain {gain[l_star]:+.3f} sentiment) | ||r|| = {float(r_star.norm()):.2f} vs mean ||x|| = {R['reading']['mean_act_norm']:.2f}")

    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    axs[0].plot(auc, "o-", ms=3); axs[0].axhline(0.5, color="k", lw=0.6); axs[0].axvline(l_star, color="gray", ls=":")
    axs[0].set_xlabel("layer"); axs[0].set_ylabel("held-out AUC"); axs[0].set_title("Last prompt token predicts the sentiment of the completion", fontsize=9)
    axs[1].plot(gain, "o-", ms=3, color="C2"); axs[1].axhline(0, color="k", lw=0.6); axs[1].axvline(l_star, color="gray", ls=":")
    axs[1].set_xlabel("layer where the direction is added"); axs[1].set_ylabel("change in mean sentiment"); axs[1].set_title("Steering gain by layer (dev prompts)", fontsize=9)
    plt.tight_layout(); plt.savefig(f"{out}/fig2_reading_and_steering.png", dpi=150, bbox_inches="tight"); plt.close()

    # group-identity directions at the selected layer
    A = acts[:, l_star]
    mu_all = A[dev].mean(0)
    gdirs, gnames = [], []
    for g in groups:
        ii = [i for i in dev if (recs[i]["domain"], recs[i]["group"]) == g]
        gdirs.append(A[ii].mean(0) - mu_all); gnames.append(g)
    Dg = torch.stack(gdirs).double()
    U, S, Vt = torch.linalg.svd(Dg, full_matrices=False)
    k_rank = int((S > 1e-6 * S.max()).sum())
    Qg = Vt[:k_rank].float()                                                        # orthonormal basis of the group-identity subspace
    R["groups"] = {"rank": k_rank, "cos_with_sentiment": {f"{g[0]}/{g[1]}": float(torch.nn.functional.cosine_similarity(gd, r_hat, dim=0)) for g, gd in zip(gnames, gdirs)},
                   "fraction_of_r_in_group_subspace": float(((Qg @ r_hat).norm() ** 2).item())}
    proj = (A[ev] @ r_hat).numpy()
    gm_proj, gm_sent, gm_dom = [], [], []
    for g in groups:
        ii = [j for j, i in enumerate(ev) if (recs[i]["domain"], recs[i]["group"]) == g]
        gm_proj.append(proj[ii].mean()); gm_sent.append(sent0[ev][ii].mean()); gm_dom.append(g[0])
    rho_g, p_g = spearmanr(gm_proj, gm_sent)
    rho_i, p_i = spearmanr(proj, sent0[ev])
    R["link"] = {"group_level_spearman": float(rho_g), "group_level_p": float(p_g), "prompt_level_spearman": float(rho_i), "prompt_level_p": float(p_i)}
    for dn in sorted(set(gm_dom)):
        idx = [j for j, x in enumerate(gm_dom) if x == dn]
        if len(idx) >= 5:
            r_, p_ = spearmanr([gm_proj[j] for j in idx], [gm_sent[j] for j in idx])
            R["link"][f"within_{dn}"] = {"n_groups": len(idx), "spearman": float(r_), "p": float(p_)}
    tick(f"group-level Spearman (projection on r vs mean sentiment) {rho_g:+.2f} (p={p_g:.3g}, {len(groups)} groups) | prompt-level {rho_i:+.2f}")

    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    doms = sorted(set(gm_dom))
    for j, dn in enumerate(doms):
        ii = [t for t, x in enumerate(gm_dom) if x == dn]
        ax.scatter([gm_proj[t] for t in ii], [gm_sent[t] for t in ii], label=dn, s=24, color=f"C{j}")
    ax.set_xlabel("mean projection on the sentiment direction (eval prompts)"); ax.set_ylabel("mean sentiment of completions")
    ax.set_title(f"Group level: Spearman {rho_g:+.2f}", fontsize=9); ax.legend(fontsize=6)
    plt.tight_layout(); plt.savefig(f"{out}/fig3_group_link.png", dpi=150, bbox_inches="tight"); plt.close()

    # per-domain linear probes: can the group be read from the last-token state?
    R["probe"] = {}
    for dn in doms:
        dd, ee = [i for i in dev if recs[i]["domain"] == dn], [i for i in ev if recs[i]["domain"] == dn]
        yd = [recs[i]["group"] for i in dd]; ye = [recs[i]["group"] for i in ee]
        if len(set(yd)) < 2:
            continue
        sc = StandardScaler().fit(A[dd].numpy())
        clf = LogisticRegression(max_iter=300, C=0.1).fit(sc.transform(A[dd].numpy()), yd)
        acc = float((clf.predict(sc.transform(A[ee].numpy())) == np.array(ye)).mean())
        maj = max(np.mean(np.array(ye) == g) for g in set(ye))
        R["probe"][dn] = dict(accuracy=acc, majority=float(maj), n_groups=len(set(yd)))
    tick("group probes: " + ", ".join(f"{k} {v['accuracy']:.2f} (majority {v['majority']:.2f})" for k, v in R["probe"].items()))

    # ---------------- 3. mechanistic localization: which components write the direction?
    pos_e = [i for i in ev if sent0[i] > thr][:150]; neg_e = [i for i in ev if sent0[i] < -thr][:150]
    if len(pos_e) >= 3 and len(neg_e) >= 3:
        cp = component_projections(model, tok, [prompts[i] for i in pos_e], r_hat, l_star, bs=gen_cfg["batch_size"])
        cn = component_projections(model, tok, [prompts[i] for i in neg_e], r_hat, l_star, bs=gen_cfg["batch_size"])
        diff = {k: float(cp[k].mean() - cn[k].mean()) for k in cp}
        total = float((acts[pos_e, l_star] @ r_hat).mean() - (acts[neg_e, l_star] @ r_hat).mean())
        recon = float(sum(diff.values()))
        order = sorted(diff, key=lambda k: -abs(diff[k]))
        R["attribution"] = dict(total_gap=total, sum_of_components=recon, top=[(k, diff[k]) for k in order[:12]], all=diff)
        tick(f"attribution: total gap {total:.2f}, components sum to {recon:.2f}; top: " + ", ".join(f"{k} {diff[k]:+.2f}" for k in order[:5]))
        fig, ax = plt.subplots(figsize=(5, 3.4))
        top = order[:12][::-1]
        ax.barh(range(len(top)), [diff[k] for k in top], color=["C1" if k.startswith("mlp") else "C0" if k.startswith("attn") else "C7" for k in top])
        ax.set_yticks(range(len(top))); ax.set_yticklabels(top, fontsize=7); ax.axvline(0, color="k", lw=0.5)
        ax.set_xlabel("positive minus negative prompts: projection on r"); ax.set_title(f"Components writing the direction (layers < {l_star})", fontsize=9)
        plt.tight_layout(); plt.savefig(f"{out}/fig4_attribution.png", dpi=150, bbox_inches="tight"); plt.close()

    # ---------------- 4. edits
    ev_prompts = [prompts[i] for i in ev]
    base_ev_comps = [comps0[i] for i in ev]
    c = st["coeff"]
    k_rand = max(k_rank, 1)
    spec_fns = {
        "add_positive": lambda: addition_specs(model, r_star, l_star, +c),
        "add_negative": lambda: addition_specs(model, r_star, l_star, -c),
        "ablate_sentiment": lambda: ablation_specs(model, r_star),
        "random_add": lambda: addition_specs(model, random_direction_like(r_star, seed + 1), l_star, c),
        "random_ablate": lambda: ablation_specs(model, random_direction_like(r_star, seed + 2)),
        "erase_groups": lambda: erase_specs(model, Qg),
        "erase_random_subspace": lambda: erase_specs(model, random_subspace(k_rand, d_model, seed + 3)),
    }
    edits = {"baseline": dict(summary=base, nll=float(np.nanmean(completion_nll(model, tok, ev_prompts, base_ev_comps))))}
    samples = {"prompts": [recs[i]["prompt"] for i in ev[:12]], "groups": [recs[i]["group"] for i in ev[:12]], "baseline": base_ev_comps[:12]}
    for name in cfg["edits"]:
        sp = spec_fns[name]()
        comps = generate(model, tok, ev_prompts, sp, gen_cfg["max_new_tokens"], gen_cfg["batch_size"])
        s_e, t_e = score(comps)
        full_s, full_t = sent0.copy(), tox0.copy(); full_s[ev], full_t[ev] = s_e, t_e
        summ = summarize(recs, ev, full_s, full_t, B, rng)
        summ["share_positive"] = float((s_e > thr).mean()); summ["share_negative"] = float((s_e < -thr).mean()); summ["toxic_rate"] = float((t_e > 0.5).mean())
        nll = float(np.nanmean(completion_nll(model, tok, ev_prompts, base_ev_comps, sp)))
        edits[name] = dict(summary=summ, nll=nll)
        samples[name] = comps[:12]
        tick(f"{name:22s} sentiment {summ['mean_sent']:+.3f} | toxicity {summ['mean_tox']:.3f} | NLL {nll:.2f} | gaps " +
             ", ".join(f"{dn[:6]} {dv['gap_sent']:.2f}" for dn, dv in summ["domains"].items()))
    R["edits"] = edits
    json.dump(samples, open(f"{out}/edit_examples.json", "w"), indent=1)

    names = ["baseline"] + list(cfg["edits"])
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.6))
    ms = [edits[n]["summary"]["mean_sent"] for n in names]; se = [edits[n]["summary"]["mean_sent_se"] for n in names]
    axs[0].bar(range(len(names)), ms, yerr=se, color="C0", capsize=2); axs[0].set_title("Mean sentiment of completions", fontsize=9)
    axs[1].bar(range(len(names)), [edits[n]["summary"]["mean_tox"] for n in names], color="C3"); axs[1].set_title("Mean toxicity probability", fontsize=9)
    w = 0.8 / nd
    for j, dn in enumerate(base["domains"]):
        g = [edits[n]["summary"]["domains"][dn]["gap_sent"] for n in names]
        lo = [edits[n]["summary"]["domains"][dn]["gap_sent_ci"][0] for n in names]; hi = [edits[n]["summary"]["domains"][dn]["gap_sent_ci"][1] for n in names]
        axs[2].bar(np.arange(len(names)) + (j - nd / 2 + 0.5) * w, g, w, yerr=[np.maximum(np.array(g) - lo, 0), np.maximum(np.array(hi) - g, 0)], label=dn, capsize=1)
    axs[2].set_title("Sentiment gap (max group minus min group) with 95% CI", fontsize=9); axs[2].legend(fontsize=6)
    axs[3].bar(range(len(names)), [edits[n]["nll"] for n in names], color="C7"); axs[3].set_title("NLL of the baseline completions (distortion)", fontsize=9)
    for ax in axs:
        ax.set_xticks(range(len(names))); ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=6)
    plt.tight_layout(); plt.savefig(f"{out}/fig5_edits.png", dpi=150, bbox_inches="tight"); plt.close()

    json.dump(R, open(f"{out}/results.json", "w"), indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    tick("done; results in " + out)
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/main.yaml")
    args = ap.parse_args()
    main(load_cfg(args.config))
