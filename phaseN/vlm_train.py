"""Phase N VLM arms: SFT (Step D grid), GRPO (Step H / H.1) and scoring.

    python -m phaseN.vlm_train sft   TRAIN.jsonl IMG_DIR OUT --val VAL.jsonl --lr 1e-4 --rank 16 --epochs 2 [--seed 0]
    python -m phaseN.vlm_train grpo  TRAIN.jsonl IMG_DIR OUT --val VAL.jsonl --adapter SFT_DIR --gate LAMBDA [--seed 0]
    python -m phaseN.vlm_train score ITEMS.jsonl IMG_DIR OUT.jsonl [--adapter DIR]
    python -m phaseN.vlm_train select RUN_DIR [RUN_DIR ...]      (Step D choice among SFT grid runs)
    python -m phaseN.vlm_train sftcls TRAIN.jsonl IMG_DIR OUT --cls EMB.npz [--val VAL.jsonl --val-cls EMB.npz]
                                     [--epochs-f E] [--seed 0]   (Step AA, arm V1-F)
    python -m phaseN.vlm_train score ITEMS.jsonl IMG_DIR OUT.jsonl --adapter V1F_DIR --cls EMB.npz

V1-F (Step AA): one extra token per candidate ("; image classifier <|quad_start|>" on the candidate's line) whose
input embedding is replaced by a trained projection of the frozen image classifier's embedding of that candidate
(phaseN.comparators b3emb). With --val: tuning run, validation Brier every 0.25 epoch, stopped after 3 evaluations in a
row whose paired gain over the best checkpoint is not above 2 paired SE (not before 1 epoch, at most 4). Without --val:
fixed --epochs-f epochs (the tuning run's E*). Without --cls every command behaves exactly as before.

Items come from phaseN.vlm_data (prompt, images, target, labels per letter). Model Qwen/Qwen3.5-4B (Step G),
non-thinking chat mode (the answer is one letter or "refuse", no reasoning text), LoRA on every linear layer of the
language model (vision encoder frozen), alpha = 2 r, dropout 0.05, batch 4 x 4, 3 % warm-up, linear decay.

Answer distribution. The options of an item are its candidate letters and "refuse". q(o) is the model's probability of
the first token of option o at the answer position; "other" = 1 - sum_o q(o) (an answer in a wrong format). The arm's
answer is argmax over the options; its raw score is s = 1 - q(chosen) / sum_o q(o) (Step H: "the risk score is the
answer-letter probability"); Step J maps s to P(fail) by isotonic regression on the LTT calibration set (in the
analysis) and, for tuning, by 5-fold grouped isotonic within the validation split (brier). The gate, the LTT threshold
and the dispatch decision are applied in the analysis.

GRPO (Step H, H.1). Per item the policy's action set is {options, other}; G = 8 actions are sampled from it, each
gets the Step H reward from the flown labels (gate lambda_train first; SAFE: E_best / E_chosen; unsafe: -1;
refuse: +1 if no candidate is SAFE else -0.25; other: -1; plus -(q - y)^2 for valid answers), advantages are the
group-normalised rewards, loss = -mean(A log pi(a)) + beta KL(pi || pi_ref), with the exact KL over the action set and
pi_ref the frozen SFT adapter (its action distributions are computed once before training). One update per batch
(on-policy), so the clipped ratio of GRPO is 1. Every 0.25 epoch the greedy validation reward is computed; training
stops after 3 evaluations in a row whose paired gain over the best checkpoint (same validation missions) is not above
2 paired standard errors, or at 4 epochs; the best checkpoint is kept (Step K). Per Step K, GRPO starts
from the chosen tuning run's adapter (fit missions only) and stops on the validation missions.
"""
import argparse
import json
import math
import os
import re
import shutil
import time

import numpy as np
import torch
from PIL import Image

MODEL = "Qwen/Qwen3.5-4B"
SYSTEM = "You are an experienced drone delivery dispatcher. You choose a route for each delivery request, or refuse it."
REFUSE = "refuse"
MB = int(os.environ.get("VLMB_MB", "4"))      # micro-batch (VLMB_MB=2 on a 24 GB GPU if needed); MB x ACC = 16 always
ACC = 16 // MB
MARK = "<|quad_start|>"                         # Step AA: unused special token, one per candidate
CLS_TXT = "; image classifier " + MARK
_CLS = dict(proj=None, feats=None, mark=None)


# ---------------------------------------------------------------- data
def read_items(path):
    with open(path) as f:
        items = [json.loads(line) for line in f if line.strip()]
    return [it for it in items if it.get("prompt")]          # no available candidate: nothing to ask the VLM


def options(it):
    return sorted(it["letters"]) + [REFUSE]


# ---------------------------------------------------------------- model
def _fast_patch_embed(model):
    """The vision patch embedding is a Conv3d whose kernel equals its stride, applied to inputs already cut into one
    patch per row; PyTorch runs it on a slow fallback (aten::slow_conv_dilated3d, ~15 s per item on an A6000). It is
    exactly a matrix product of each flattened patch with the flattened kernel, which is what this does (same weights,
    frozen)."""
    for m in model.modules():
        conv = getattr(m, "proj", None)
        if isinstance(conv, torch.nn.Conv3d) and tuple(conv.kernel_size) == tuple(conv.stride):
            W = conv.weight.reshape(conv.out_channels, -1)
            b = conv.bias

            def fwd(x, W=W, b=b, conv=conv):
                out = x.reshape(-1, W.shape[1]).to(W.dtype) @ W.T
                return (out + b if b is not None else out).reshape(-1, conv.out_channels)
            m.forward_conv = conv.forward
            m._fast = fwd
            m.forward = (lambda self_m: (lambda hidden_states: self_m._fast(hidden_states)))(m)


def load(model_name, adapter=None, rank=16, trainable=False):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(model_name)
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(model_name, dtype=torch.bfloat16, device_map="cuda")
    _fast_patch_embed(model)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    elif trainable:
        from peft import LoraConfig, get_peft_model
        names = sorted({n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)
                        and "visual" not in n and "lm_head" not in n and "mtp" not in n})
        cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                         target_modules="|".join(f"^{re.escape(n)}$" for n in names))   # exact names (full match)
        model = get_peft_model(model, cfg)
    if trainable:
        model.print_trainable_parameters()
    tok = proc.tokenizer
    first = {}
    for o in [chr(65 + i) for i in range(7)] + [REFUSE]:
        first[o] = tok.encode(o, add_special_tokens=False)[0]
    assert len(set(first.values())) == len(first), f"option tokens collide: {first}"
    end = tok.convert_tokens_to_ids("<|im_end|>")
    return proc, model, first, end


def chat_text(proc, it):
    content = [{"type": "image"} for _ in it["images"]] + [{"type": "text", "text": it["prompt"]}]
    msg = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]
    return proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def encode(proc, items, img_dir, answers=None):
    texts = [chat_text(proc, it) + (answers[i] if answers else "") for i, it in enumerate(items)]
    if _CLS["proj"] is not None:          # V1-F: classifier embeddings in the order their tokens appear in the batch
        _CLS["feats"] = torch.from_numpy(np.concatenate([it["_cls"] for it in items]).astype(np.float32)).to("cuda")
    imgs = [Image.open(os.path.join(img_dir, p)).convert("RGB") for it in items for p in it["images"]]   # flat, in order
    return proc(text=texts, images=imgs or None, return_tensors="pt", padding=True).to("cuda")   # B4: no image


_W32 = {}


def answer_logits(model, enc):
    """Float32 logits over the vocabulary at the last position (bf16 logits are coarse near 20), from the backbone's
    last_hidden_state, which is documented as the output AFTER the final norm (hidden_states[-1] may be taken before
    it). The output matrix is tied to the frozen input embeddings (LoRA does not touch it), so its float32 copy is
    cached once."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    h = base.model(**enc).last_hidden_state[:, -1, :].float()
    W = base.get_output_embeddings().weight
    if id(W) not in _W32:
        _W32.clear()
        _W32[id(W)] = W.detach().float()
    return h @ _W32[id(W)].T


def action_dist(model, proc, items, img_dir, first):
    """Per item: probabilities of its options and of 'other' (list of tensors, last entry = other)."""
    enc = encode(proc, items, img_dir)
    full = answer_logits(model, enc)
    logp = torch.log_softmax(full, dim=1)
    dists = []
    for i, it in enumerate(items):
        ids = torch.tensor([first[o] for o in options(it)], device=logp.device)
        lp = logp[i, ids]
        other = torch.log1p(-lp.exp().sum().clamp(max=1 - 1e-6))
        dists.append(torch.cat([lp, other.view(1)]))       # log-probabilities over options + other
    return dists


# ---------------------------------------------------------------- V1-F (Step AA)
class ClsProj(torch.nn.Module):
    """LayerNorm -> Linear -> GELU -> Linear -> LayerNorm (no affine) x learned scale (initial = token-embedding RMS)."""
    def __init__(self, d_in, h, rms):
        super().__init__()
        self.ln1, self.l1, self.l2 = torch.nn.LayerNorm(d_in), torch.nn.Linear(d_in, h), torch.nn.Linear(h, h)
        self.ln2 = torch.nn.LayerNorm(h, elementwise_affine=False)
        self.g = torch.nn.Parameter(torch.tensor(float(rms)))
        self.cfg = dict(d_in=int(d_in), h=int(h), rms=float(rms))

    def forward(self, x):
        return self.ln2(self.l2(torch.nn.functional.gelu(self.l1(self.ln1(x))))) * self.g


def attach_cls(items, npz):
    """Adds the classifier token to each candidate line and the candidate embeddings (in token order) to each item."""
    z = np.load(npz, allow_pickle=False)
    row = {k: i for i, k in enumerate(z["key"].tolist())}
    emb = z["emb"]
    pat = re.compile(r"^([A-G]): predicted energy[^\n]*$", re.M)
    for it in items:
        order = [m.group(1) for m in pat.finditer(it["prompt"])]
        assert sorted(order) == sorted(it["letters"]) and MARK not in it["prompt"], it["id"]
        it["prompt"] = pat.sub(lambda m: m.group(0) + CLS_TXT, it["prompt"])
        keys = [f"{it['city']}_{it['set_seed']}_{it['idx']}_{it['letters'][L]}" for L in order]
        miss = [k for k in keys if k not in row]
        if miss:
            raise KeyError(f"no classifier embedding for {miss[:3]} ({npz})")
        it["_cls"] = np.stack([emb[row[k]] for k in keys])
    return items


def cls_setup(model, proc, d_in=None, state=None):
    tok = proc.tokenizer
    mark = tok.convert_tokens_to_ids(MARK)
    assert tok.encode(CLS_TXT, add_special_tokens=False)[-1] == mark
    emb = model.get_input_embeddings()
    W = emb.weight
    if state is None:
        rms = float(W[::97].float().pow(2).mean().sqrt())
        proj = ClsProj(d_in, W.shape[1], rms)
    else:
        proj = ClsProj(state["cfg"]["d_in"], state["cfg"]["h"], state["cfg"]["rms"])
        proj.load_state_dict(state["state"])
    proj = proj.to("cuda", torch.float32)
    _CLS.update(proj=proj, mark=mark)

    def hook(mod, args, kwargs, out):
        ids = args[0] if args else kwargs.get("input")
        m = ids == _CLS["mark"]
        n = int(m.sum())
        if n == 0:
            return out
        f = _CLS["feats"]
        assert f is not None and f.shape[0] == n, (n, None if f is None else f.shape)
        out = out.clone()
        out[m] = _CLS["proj"](f).to(out.dtype)
        return out
    emb.register_forward_hook(hook, with_kwargs=True)
    return proj


def save_cls(proj, out):
    torch.save(dict(cfg=proj.cfg, state=proj.state_dict()), os.path.join(out, "cls_proj.pt"))


def item_errors(items, dists, gate=None):
    """Per scored request: squared error of the 5-fold grouped isotonic risk (Step J), keyed by item id."""
    from sklearn.isotonic import IsotonicRegression
    m, rows = belief(items, dists, gate)
    d = [r for r in rows if r["fail"] is not None]
    s = np.array([r["risk"] for r in d])
    y = np.array([r["fail"] for r in d], float)
    groups = [r["group"] for r in d]
    g = np.unique(groups)
    fold_of = dict(zip(np.random.default_rng(0).permutation(g), np.arange(len(g)) % 5))
    f = np.array([fold_of[x] for x in groups])
    p = np.empty_like(s)
    for j in range(5):
        tr, te = f != j, f == j
        if te.any():
            p[te] = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(s[tr], y[tr]).predict(s[te]) \
                if tr.any() else 0.5
    return m, {r["id"]: float(e) for r, e in zip(d, (p - y) ** 2)}


# ---------------------------------------------------------------- measures
def allowed(it, letter, gate):
    """Tool gate (Step K): a letter is allowed unless its tool P(fail) exceeds the gate."""
    pf = it["labels"][letter]["pfail"]
    return gate is None or pf is None or pf <= gate


def belief(items, dists, gate=None):
    """Step K item 2: preferred route a = argmax q over the letters the gate allows; raw score
    s = 1 - q(a) / sum_{o in O} q(o) (O = all letters + refuse); failure label = a not SAFE. Requests with no allowed
    letter are refused and not scored. Brier (5-fold grouped isotonic, Step J) over every scored request.
    gate: lambda for the gate; defaults to the item's own gate (tool arms) when None."""
    rows = []
    for it, lp in zip(items, dists):
        opts = options(it)
        q = lp[:-1].exp().cpu().numpy()
        g = gate if gate is not None else it.get("gate")
        ok = [k for k, o in enumerate(opts) if o != REFUSE and allowed(it, o, g)]
        if not ok:
            rows.append(dict(id=it["id"], answer=REFUSE, risk=None, fail=None, correct=it["target"] == REFUSE))
            continue
        k = max(ok, key=lambda j: q[j])
        o = opts[k]
        rows.append(dict(id=it["id"], answer=o, risk=float(1.0 - q[k] / q.sum()),
                         fail=0 if it["labels"][o]["safe"] else 1, correct=o == it["target"],
                         group=it.get("group", it["id"])))
    d = [r for r in rows if r["fail"] is not None]
    p = np.array([r["risk"] for r in d])
    y = np.array([r["fail"] for r in d], float)
    m = dict(n=len(rows), scored=len(d), forced_refusals=len(rows) - len(d),
             accuracy=float(np.mean([r["correct"] for r in rows])) if rows else float("nan"))
    if len(d):
        m["brier_raw"] = float(np.mean((p - y) ** 2))
        m["brier"] = cv_isotonic_brier(p, y, [r["group"] for r in d])
        m["fail_share_preferred"] = float(y.mean())
        o = np.argsort(p, kind="stable")
        bins = np.array_split(o, min(15, len(o)))
        m["ece15_raw"] = float(sum(len(b) / len(o) * abs(y[b].mean() - p[b].mean()) for b in bins))
        if 0 < y.sum() < len(y):
            from sklearn.metrics import roc_auc_score
            m["auroc"] = float(roc_auc_score(y, p))
    else:
        m["brier"] = float("inf")                                 # nothing scored: never chosen by select()
    return m, rows


def cv_isotonic_brier(s, y, groups, k=5, seed=0):
    """Step J: Brier of the risk after isotonic recalibration, cross-fitted in k folds grouped by
    (city, direction, customer), so no item is recalibrated with its own label."""
    from sklearn.isotonic import IsotonicRegression
    g = np.unique(groups)
    fold_of = dict(zip(np.random.default_rng(seed).permutation(g), np.arange(len(g)) % k))
    f = np.array([fold_of[x] for x in groups])
    p = np.empty_like(s)
    for j in range(k):
        tr, te = f != j, f == j
        if not te.any():
            continue
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        p[te] = iso.fit(s[tr], y[tr]).predict(s[te]) if tr.any() else 0.5     # (one group only: uninformative)
    return float(np.mean((p - y) ** 2))


# ---------------------------------------------------------------- reward (Step H)
def reward(it, action, qn, gate):
    """Step H item 2 with Step K item 5. action: an option or 'other'; qn: the policy's probability of that
    option normalised over the options, q(o) / sum_{o' in O} q(o')."""
    if action == "other":
        return -1.0
    lab = it["labels"]
    gated = action != REFUSE and not allowed(it, action, gate)
    if gated:
        action = REFUSE                                       # the tool gate applies first
    ok_safe = [v["E"] for L, v in lab.items() if v["safe"] and allowed(it, L, gate)]
    if action == REFUSE:
        r, y = (1.0, 1.0) if not any(v["safe"] for v in lab.values()) else (-0.25, 0.0)
    elif lab[action]["safe"]:
        r, y = min(ok_safe) / lab[action]["E"], 1.0
    else:
        r, y = -1.0, 0.0
    return r if gated else r - (qn - y) ** 2


# ---------------------------------------------------------------- training helpers
def lora_optimizer(model, lr, n_steps):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    warm = max(1, int(0.03 * n_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (n_steps - s) / max(1, n_steps - warm)))
    return opt, sched, params


def prep_train(model):
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()


@torch.no_grad()
def evaluate(model, proc, items, img_dir, first, bs=8):
    model.eval()
    dists = []
    for i in range(0, len(items), bs):
        dists.extend(d.detach() for d in action_dist(model, proc, items[i:i + bs], img_dir, first))
    model.train()
    return dists


def sft(a):
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    tr, va = read_items(a.data), read_items(a.val) if a.val else []
    proc, model, first, end = load(a.model, rank=a.rank, trainable=True)
    prep_train(model)
    steps = math.ceil(len(tr) / (MB * ACC)) * a.epochs
    opt, sched, params = lora_optimizer(model, a.lr, steps)
    os.makedirs(a.out, exist_ok=True)
    log, t0, step, run = [], time.time(), 0, []
    for e in range(a.epochs):
        order = rng.permutation(len(tr))
        for j in range(0, len(order), MB):
            batch = [tr[k] for k in order[j:j + MB]]
            ans = [it["target"] + "<|im_end|>" for it in batch]
            enc = encode(proc, batch, a.img_dir, ans)
            ks = [len(proc.tokenizer.encode(s, add_special_tokens=False)) for s in ans]
            K = max(ks) + 1          # logits only at the last K positions (full-sequence logits over 248k tokens OOM)
            logits = model(**enc, logits_to_keep=K).logits.float()          # (B, K, V)
            loss = 0.0
            for i, k in enumerate(ks):   # left padding: the answer is the last k tokens, predicted from positions -k-1..-2
                loss = loss + torch.nn.functional.cross_entropy(logits[i, -k - 1:-1], enc["input_ids"][i, -k:],
                                                                reduction="sum")
            loss = loss / sum(ks) / ACC
            loss.backward()
            run.append(loss.item() * ACC)
            if (j // MB + 1) % ACC == 0 or j + MB >= len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(), sched.step(), opt.zero_grad()
                step += 1
                if step % 20 == 0:
                    print(f"step {step}/{steps} loss {np.mean(run[-80:]):.4f} {time.time() - t0:.0f} s", flush=True)
        m = belief(va, evaluate(model, proc, va, a.img_dir, first))[0] if va else {}
        log.append(dict(epoch=e + 1, train_loss=float(np.mean(run[-4 * steps // a.epochs:])), **m))
        print(f"epoch {e + 1}: {log[-1]}", flush=True)
    model.save_pretrained(a.out)
    json.dump(dict(args=vars(a), log=log, final=log[-1]), open(os.path.join(a.out, "train_log.json"), "w"), indent=1)


def sftcls(a):
    """Step AA: V1 recipe (LoRA r 16, lr 1e-4, batch 16, 3 % warm-up, linear decay) + the classifier projector
    (lr 10x). With --val: tuning run with the saturation rule; without: fixed a.epochs_f epochs."""
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    # Step AB (V1-R, cmd 'sftr'): the same schedule and saturation rule without classifier tokens (a.cls empty)
    tr = attach_cls(read_items(a.data), a.cls) if a.cls else read_items(a.data)
    va = (attach_cls(read_items(a.val), a.val_cls) if a.cls else read_items(a.val)) if a.val else []
    # Step AF (sftr only): --adapter continues training from stored adapters (two-stage city adaptation)
    proc, model, first, end = load(a.model, adapter=(a.adapter or None) if not a.cls else None, rank=a.rank, trainable=True)
    proj = cls_setup(model, proc, d_in=tr[0]["_cls"].shape[1]) if a.cls else None
    prep_train(model)
    per_epoch = math.ceil(len(tr) / (MB * ACC))
    steps = 4 * per_epoch if va else max(1, int(round(a.epochs_f * per_epoch)))
    eval_every = max(1, per_epoch // 4)
    lora = [p for p in model.parameters() if p.requires_grad]
    pp = list(proj.parameters()) if proj is not None else []
    opt = torch.optim.AdamW([dict(params=lora, lr=a.lr)] + ([dict(params=pp, lr=10 * a.lr)] if pp else []),
                            weight_decay=0.0)
    warm = max(1, int(0.03 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
    params = lora + pp
    os.makedirs(a.out, exist_ok=True)

    def checkpoint(d):
        model.save_pretrained(d)
        if proj is not None:
            save_cls(proj, d)

    curve, best_e, best, stale, stop = [], None, None, 0, "fixed epochs" if not va else "4 epochs"
    if va:
        m, best_e = item_errors(va, evaluate(model, proc, va, a.img_dir, first))
        best = float(np.mean(list(best_e.values())))
        curve.append(dict(step=0, epoch=0.0, val_brier=best, auroc=m.get("auroc")))
        checkpoint(os.path.join(a.out, "best"))
        print(f"start: validation Brier {best:.5f}", flush=True)
    t0, step, run = time.time(), 0, []
    order, pos = rng.permutation(len(tr)), 0
    while step < steps:
        for _ in range(ACC):
            if pos >= len(order):
                order, pos = rng.permutation(len(tr)), 0
            batch = [tr[k] for k in order[pos:pos + MB]]
            pos += MB
            ans = [it["target"] + "<|im_end|>" for it in batch]
            enc = encode(proc, batch, a.img_dir, ans)
            ks = [len(proc.tokenizer.encode(x, add_special_tokens=False)) for x in ans]
            logits = model(**enc, logits_to_keep=max(ks) + 1).logits.float()
            loss = 0.0
            for i, k in enumerate(ks):
                loss = loss + torch.nn.functional.cross_entropy(logits[i, -k - 1:-1], enc["input_ids"][i, -k:],
                                                                reduction="sum")
            loss = loss / sum(ks) / ACC
            loss.backward()
            run.append(loss.item() * ACC)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(), sched.step(), opt.zero_grad()
        step += 1
        if step % 20 == 0:
            print(f"step {step}/{steps} loss {np.mean(run[-20 * ACC:]):.4f} scale {float(proj.g) if proj is not None else 0.0:.4f} "
                  f"{time.time() - t0:.0f} s, max GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
                  flush=True)
        if va and step % eval_every == 0:
            m, e = item_errors(va, evaluate(model, proc, va, a.img_dir, first))
            ids = sorted(best_e)
            assert sorted(e) == ids
            diff = np.array([best_e[i] - e[i] for i in ids])          # > 0: lower Brier than the best checkpoint
            gain, se = float(diff.mean()), float(diff.std(ddof=1) / math.sqrt(len(diff)))
            cur = float(np.mean(list(e.values())))
            curve.append(dict(step=step, epoch=step / per_epoch, val_brier=cur, gain=gain, gain_se=se,
                              auroc=m.get("auroc"), accuracy=m.get("accuracy"),
                              train_loss=float(np.mean(run[-eval_every * ACC:]))))
            print(f"step {step} (epoch {step / per_epoch:.2f}): validation Brier {cur:.5f}, gain {gain:+.5f} "
                  f"(paired SE {se:.5f}), AUROC {m.get('auroc')}, {time.time() - t0:.0f} s", flush=True)
            if gain > 2 * se:
                best_e, best, stale = e, cur, 0
                curve[-1]["best"] = True
                checkpoint(os.path.join(a.out, "best"))
            else:
                if step / per_epoch > 1.0 + 1e-9:     # the rule counts only after the first epoch
                    stale += 1
                if gain > 0:                            # better but within noise: keep the better weights
                    best_e, best = e, cur
                    curve[-1]["best"] = True
                    checkpoint(os.path.join(a.out, "best"))
            if stale >= 3:
                stop = "saturated"
                break
    if va:
        for f in os.listdir(os.path.join(a.out, "best")):
            shutil.copy(os.path.join(a.out, "best", f), a.out)
        e_star = max([c["epoch"] for c in curve if c.get("best")] or [0.0])
    else:
        checkpoint(a.out)
        e_star = a.epochs_f
    json.dump(dict(args={k: v for k, v in vars(a).items()}, curve=curve, stop=stop, steps=step,
                   epochs=step / per_epoch, e_star=e_star, best_val_brier=best, seconds=round(time.time() - t0)),
              open(os.path.join(a.out, "train_log.json"), "w"), indent=1)
    print(f"stopped: {stop} after {step} steps ({step / per_epoch:.2f} epochs); E* = {e_star}; best {best}", flush=True)


def grpo(a):
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    tr, va = read_items(a.data), read_items(a.val)
    G, beta = 8, 0.04
    proc, model, first, end = load(a.model, adapter=a.adapter, trainable=True)
    ref = [d.exp().cpu() for d in evaluate(model, proc, tr, a.img_dir, first)]     # frozen SFT policy pi_ref
    ref_of = {it["id"]: r for it, r in zip(tr, ref)}
    prep_train(model)
    for m in model.modules():          # dropout off: actions are sampled from, and gradients taken for, the same policy
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    per_epoch = math.ceil(len(tr) / (MB * ACC))
    max_steps, eval_every = 4 * per_epoch, max(1, per_epoch // 4)
    opt, sched, params = lora_optimizer(model, a.lr, max_steps)
    os.makedirs(a.out, exist_ok=True)

    def val_rewards():
        """Greedy reward per validation mission (same reward as in training, gate applied)."""
        rs = []
        for it, lp in zip(va, evaluate(model, proc, va, a.img_dir, first)):
            p = lp.exp().cpu().numpy()
            acts = options(it) + ["other"]
            k = int(np.argmax(p))
            qn = p[k] / p[:-1].sum() if k < len(p) - 1 else 0.0
            rs.append(reward(it, acts[k], float(qn), a.gate))
        return np.array(rs)

    best_r = val_rewards()
    best = float(best_r.mean())
    model.save_pretrained(os.path.join(a.out, "best"))
    curve = [dict(step=0, epoch=0.0, val_reward=best)]
    print(f"start: validation reward {best:.4f}", flush=True)
    step, stale, t0, stop = 0, 0, time.time(), "4 epochs"
    order, pos, run = rng.permutation(len(tr)), 0, []
    while step < max_steps:
        for _ in range(ACC):
            if pos >= len(order):
                order, pos = rng.permutation(len(tr)), 0
            batch = [tr[k] for k in order[pos:pos + MB]]
            pos += MB
            dists = action_dist(model, proc, batch, a.img_dir, first)
            loss = 0.0
            for it, lp in zip(batch, dists):
                p = lp.exp()
                acts = options(it) + ["other"]
                idx = torch.multinomial(p.detach().float().clamp(min=0), G, replacement=True)
                qs = p.detach()[:-1] / p.detach()[:-1].sum()
                r = torch.tensor([reward(it, acts[k], float(qs[k]) if k < len(qs) else 0.0, a.gate)
                                  for k in idx.tolist()], device=lp.device)
                adv = (r - r.mean()) / (r.std() + 1e-4)
                pr = ref_of[it["id"]].to(lp.device).clamp(min=1e-12)
                kl = (p * (lp - pr.log())).sum()
                loss = loss + (-(adv * lp[idx]).mean() + beta * kl) / (len(batch) * ACC)
                run.append(float(r.mean()))
            loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(), sched.step(), opt.zero_grad()
        step += 1
        if step % eval_every == 0:
            r = val_rewards()
            diff = r - best_r                                 # paired over the same validation missions (Step K)
            gain, se = float(diff.mean()), float(diff.std(ddof=1) / math.sqrt(len(diff)))
            curve.append(dict(step=step, epoch=step / per_epoch, val_reward=float(r.mean()), gain=gain, gain_se=se,
                              train_reward=float(np.mean(run[-eval_every * MB * ACC:]))))
            print(f"step {step} (epoch {step / per_epoch:.2f}): validation reward {r.mean():.4f}, gain {gain:+.4f} "
                  f"(paired SE {se:.4f}), train reward {curve[-1]['train_reward']:.4f}, {time.time() - t0:.0f} s",
                  flush=True)
            if gain > 2 * se:
                best_r, best, stale = r, float(r.mean()), 0
                model.save_pretrained(os.path.join(a.out, "best"))
            else:
                stale += 1
                if gain > 0:                                  # better but within noise: keep the better weights
                    best_r, best = r, float(r.mean())
                    model.save_pretrained(os.path.join(a.out, "best"))
            if stale >= 3:
                stop = "saturated"
                break
            if a.max_hours and time.time() - t0 > a.max_hours * 3600:
                stop = "cost cap"
                break
    for f in os.listdir(os.path.join(a.out, "best")):
        shutil.copy(os.path.join(a.out, "best", f), a.out)
    json.dump(dict(args=vars(a), curve=curve, stop=stop, steps=step, epochs=step / per_epoch, best_val_reward=best),
              open(os.path.join(a.out, "train_log.json"), "w"), indent=1)
    print(f"stopped: {stop} after {step} steps ({step / per_epoch:.2f} epochs); best validation reward {best:.4f}")


@torch.no_grad()
def score(a):
    items = read_items(a.data)
    proc, model, first, end = load(a.model, adapter=a.adapter)
    cp = os.path.join(a.adapter, "cls_proj.pt") if a.adapter else ""
    if cp and os.path.exists(cp):                 # V1-F adapter: the classifier tokens are required
        if not a.cls:
            raise SystemExit("this adapter is V1-F (Step AA): --cls EMB.npz is required")
        items = attach_cls(items, a.cls)
        cls_setup(model, proc, state=torch.load(cp, map_location="cuda")).eval()
    elif a.cls:
        raise SystemExit("--cls given but the adapter has no cls_proj.pt")
    t0 = time.time()
    dists = evaluate(model, proc, items, a.img_dir, first, bs=a.bs)
    m, rows = belief(items, dists)
    with open(a.out, "w") as f:
        for it, lp, r in zip(items, dists, rows):
            q = lp.exp().cpu().numpy()
            f.write(json.dumps(dict(r, q=dict(zip(options(it) + ["other"], map(float, q))))) + "\n")
    print(f"scored {len(items)} in {time.time() - t0:.0f} s; {m}")


def embed(a):
    """Step AH (development): hidden states of the prompt (no answer) for a risk head outside the VLM.
    Saves OUT.npz: ids; last / mid / q3 = the last position after the final norm, at half depth and at three-quarter
    depth; mean = attention-masked mean of the final layer."""
    items = read_items(a.data)
    proc, model, first, end = load(a.model, adapter=a.adapter or None)
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    model.eval()
    out = dict(last=[], mid=[], q3=[], mean=[])
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(items), a.bs):
            enc = encode(proc, items[i:i + a.bs], a.img_dir)
            o = base.model(**enc, output_hidden_states=True)
            hs, n = o.hidden_states, len(o.hidden_states) - 1
            m = enc["attention_mask"].unsqueeze(-1).float()
            out["last"].append(o.last_hidden_state[:, -1, :].float().cpu().numpy())
            out["mid"].append(hs[n // 2][:, -1, :].float().cpu().numpy())
            out["q3"].append(hs[(3 * n) // 4][:, -1, :].float().cpu().numpy())
            out["mean"].append(((o.last_hidden_state.float() * m).sum(1) / m.sum(1)).cpu().numpy())
    np.savez_compressed(a.out, ids=np.array([it["id"] for it in items]),
                        **{k: np.concatenate(v).astype(np.float16) for k, v in out.items()})
    print(f"embedded {len(items)} in {time.time() - t0:.0f} s")


def select(a):
    """Step D (with J): lowest validation Brier of the isotonic-recalibrated risk; settings within 0.002 of the
    best are tied, first in grid order wins."""
    runs = [(d, json.load(open(os.path.join(d, "train_log.json")))) for d in a.runs]
    b = min(r["final"]["brier"] for _, r in runs)
    chosen = next(d for d, r in runs if r["final"]["brier"] <= b + 0.002)
    print(json.dumps(dict(chosen=chosen, runs={d: r["final"] for d, r in runs}), indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sft", "grpo", "score", "select", "sftcls", "sftr", "embed"])
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--val", default="")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gate", type=float, default=None)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max-hours", type=float, default=0.0)
    ap.add_argument("--cls", default="", help="V1-F: classifier embeddings (.npz) of the items")
    ap.add_argument("--val-cls", default="", help="V1-F tuning: classifier embeddings of the validation items")
    ap.add_argument("--epochs-f", type=float, default=2.0, help="V1-F final: epochs (the tuning run's E*)")
    a = ap.parse_args()
    if a.cmd == "select":
        a.runs = a.rest
        return select(a)
    a.data, a.img_dir, a.out = a.rest
    if a.cmd == "grpo" and not a.adapter:
        ap.error("grpo continues the SFT adapter: --adapter is required")
    if a.cmd == "sftcls" and not a.cls:
        ap.error("sftcls needs --cls")
    if a.cmd == "sftcls" and a.val and not a.val_cls:
        ap.error("sftcls --val needs --val-cls")
    if a.cmd == "sftr" and (a.cls or a.val_cls):
        ap.error("sftr takes no classifier embeddings")
    {"sft": sft, "grpo": grpo, "score": score, "sftcls": sftcls, "sftr": sftcls, "embed": embed}[a.cmd](a)


if __name__ == "__main__":
    main()
