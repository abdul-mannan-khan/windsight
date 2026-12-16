# this paper, Phase N: Training & Trust protocol (2026-10-30)

One place that states how every learned part is trained, how its belief is formed, and how far it can be trusted.
Everything below is already fixed in (section given) unless marked PROPOSED (needs the first author's approval
as an step before any training result is seen).

## 1. Training (learning quality)
| Part | Recipe | Selection / stopping | Source |
|---|---|---|---|
| B2 specialist (LightGBM) | P(fail): binary GBDT + isotonic calibration on a 15 % grouped split; energy: GBDT + 5 %/95 % quantile GBDTs | 12-setting grid, lowest validation Brier on the fold's grouped 20 % split; early stopping on log-loss | Models and arms; Step D |
| V1, V0, V1-blank, B4 (Qwen3.5-4B) | LoRA SFT, alpha 2r, dropout 0.05, batch 16, 3 % warm-up | 6-setting grid (lr, r, epochs), lowest validation Brier of the risk score; chosen setting retrained, V1 with 3 seeds | Training details; Steps D, G |
| V1-RFT | SFT adapter + GRPO, graded flown-outcome reward + Brier term, KL 0.04 to the SFT policy, G = 8 | to saturation: stop after 3 validation checks (every 0.25 epoch) without a gain > 2 SE, max 4 epochs, best checkpoint | Steps H, H.1 |
| U-Net (turbulence layer) | 2.5D U-Net, FiLM on inflow, ensemble of 3 | trained on the other two cities only | Training details |
Leakage rules: the test city is never used in training or tuning; the calibration sets are used only by LTT; the VLM
sees out-of-fold B2 outputs in training; nothing from the truth wind enters a prompt or an image.

## 2. How each belief is formed
- B2: p_B2(r) = iso(f(x_r)), the isotonic-calibrated GBDT probability that candidate r fails (not SAFE), from
  dispatch-time features x_r of the planner's map. Energy belief: point estimate and 90 % interval [q_0.05, q_0.95].
- VLM arms: at the answer position the model gives q(o) for each option o in O = {candidate letters, refuse}
  (first-token probability, float32 from the final hidden state). Answer a = argmax_o q(o);
  risk p = 1 - q(a) / sum_{o in O} q(o) (the probability mass on every other answer; selective-prediction
  "softmax response"). The tool gate applies first: a letter with p_B2 > lambda is not allowed.
- Late fusion: p = (p_V1 + p_B2) / 2.
- V0-set: split-conformal set over q with coverage 1 - eps; dispatch only if the set is one letter.

## 3. Calibration and trust measures (per city, held-out from training)
With risk p_i and y_i = 1 if the dispatched route failed:
- Brier = (1/n) sum_i (p_i - y_i)^2; ECE = sum_m (|B_m|/n) |ybar_m - pbar_m| (15 equal-mass bins, also 10
  equal-width); smECE (kernel-smoothed); reliability diagram always shown with them. (Secondary; Step F.)
- Refusal quality: risk-coverage curve R(c) = failure share among the c fraction of requests with the lowest p;
  AURC = integral_0^1 R(c) dc.
- Guarantee: Learn-then-test with fixed-sequence testing and the exact binomial p-value, eps in {5 %, 1 %},
  delta = 0.1: lambda_hat is the largest threshold such that every lambda <= lambda_hat passes
  P[Bin(n_lambda, eps) <= k_lambda] <= delta. Then P(failure rate at lambda_hat > eps) <= delta, for missions of
  that city under this error model (exchangeable calibration and test). Repeated on 5 disjoint calibration sets; the
  count of sets whose test failure exceeds eps is compared with delta.
- Failure rates reported with Clopper-Pearson 95 % upper bounds: U = Beta^{-1}(0.975; k + 1, n - k).
- Uncertainty of every quantity: hierarchical bootstrap (cities, then (direction, customer) clusters, then
  missions), 10,000 draws.
- Learning quality: validation curves (SFT per epoch, GRPO per 0.25 epoch), T2 learning curve, T7 seed range and SD,
  T1 label noise (share of SAFE labels that flip when the same mission is re-flown with a second gust seed).

## 4. Epistemic vs aleatoric uncertainty (Step I, approved 2026-10-30) (secondary, no claims beyond the numbers)
- Aleatoric floor from the flights themselves: T1 gives, per candidate, two SAFE labels under independent gusts;
  the flip rate f estimates the irreducible label noise, and Brier >= the Bayes floor ~ f/2 for a binary label with
  that noise. Reported next to every Brier score.
- VLM (V1, 3 seeds s): predictive distribution qbar = (1/3) sum_s q_s over O.
  Total H(qbar) = aleatoric (1/3) sum_s H(q_s) + epistemic I = H(qbar) - (1/3) sum_s H(q_s) (mutual information).
- B2: the 5 cross-fit models k give p_k; aleatoric = mean_k p_k (1 - p_k), epistemic = Var_k(p_k).
- Reported per city: mean epistemic and aleatoric parts, and AUROC of each for predicting failure; whether the
  epistemic part is larger on the held-out city and on T5-U (wind beyond the training range) than in range.
- Cost: no extra training (uses the 3 V1 seeds, the B2 cross-fit models and the T1 flights already flown).

## Check against TrustTAI's experience (3 Nov 2026; validation data of the training cities only, no test outcome)
Source: TrustTAI notes/TRAINING_TRUST_PROTOCOL.md and H23_AUDIT_2026-10-31.md (read-only), its session's reply, and
this paper's grid logs and amendO/grid_val_chosen.jsonl. Shared entries: ~/lit_results/SHARED_LESSONS.md.
| Item | this paper now | Verdict |
|---|---|---|
| GRPO signal (V1-RFT, Steps H/H.1) | SFT start: median top-prob 0.99-1.00; expected live groups (G = 8) 0.20 London, 0.32 Manhattan, 0.31 Procedural; ~66 % of items have only "refuse" allowed (zero reward variance by construction); validation accuracy already 0.91-0.93 | Same failure as TrustTAI H23 (3.9 % live, no change). As planned, V1-RFT is expected to learn almost nothing. Decision for the first author: NO_RFT, or a fixed version under a new step |
| VLM probability vs base rate | validation Brier of s1 0.065-0.067 vs base-rate f(1-f) 0.058-0.066; AUROC 0.51-0.63; s2 Brier ~ base rate, AUROC 0.69-0.75 | The token belief carries ranking information only through s2; probabilities come from isotonic g (Step J) and from B2. Matches TrustTAI H24/H26 ("LLM reads, small calibrated model decides") |
| Tuning grid (Step D) | 6 settings within 0.008 Brier (SE ~0.01), one seed | Insensitive; report as such, not as a tuned optimum |
| SFT saturation | validation Brier flat from epoch 1 to 2-3 while train loss halves | Saturated by epoch 2; report the per-epoch curves; mild memorisation risk |
| Adapters kept | finish_verify.sh copies all results incl. adapters, md5-checked, before destroy | OK (TrustTAI lost theirs) |
| Training cut by time limit | final logs complete (all epochs) | OK |
| Epistemic split from 3 LoRA seeds | sharp q_s -> mutual information near 0 | Likely understates epistemic uncertainty; B2's 5 cross-fit models are the better epistemic estimate; state as a caveat |

## Recipe of 21 Nov 2026: city-adapted VLA with a LightGBM tool (plan Steps AB-AE, exploratory)

- Planner: wind-aware-delivery at commit 81f0e7e ('optfb', v4h7 settings). Actions: plan with wind margin 0 (A), plan
  with wind margin 0.05 (B), refuse. The 10 % margin was stopped at 475 test missions (lower SAFE deliveries).
- Data per fold: final-planner routes of the two training cities (1,000 missions each, flown in the LES), plus K
  flights of the test city from its adaptation pool (the city's train-split missions; disjoint from calibration and
  test requests), K in {0, 100, 300, 1000}, each pool item 3 times per epoch.
- Tool: LightGBM (B2 features, the fold's b2_params, isotonic) on the same routes; shown to the VLA out-of-fold in
  training (5 folds by (city, direction, customer)), full model at test.
- VLA: Qwen3.5-4B, LoRA rank 16 on the decoder, vision encoder frozen, the fold's learning rate (1e-4 / 2e-4 / 1e-4).
  Target: the lowest-margin SAFE action, else refuse.
- Stopping rule (Step AA): tuning run, seed 0, grouped validation split; validation Brier at fixed intervals;
  stop when the paired gain over 3 evaluations is within 2 SE; E* = best length; then seeds 0, 1, 2 on all training
  routes for E*. London fold: stopped after 168 steps (1.71 epochs), E* = 1.22 epochs, validation AUROC 0.70.
- Belief: q = next-token probabilities over {A, B, refuse}; risk s = q(refuse) / sum q; seeds combined by the mean of
  log s; seed spread = epistemic part. Calibration: isotonic g on the calibration half of the test requests.
  Guarantee: LTT, P(R > eps) <= 0.1 at eps 5 % and 1 %.
- Reported: SAFE deliveries and failures per request with cluster-bootstrap CIs, AUROC, Brier, smECE, risk-coverage,
  Clopper-Pearson on failures among dispatched; every scorer at every K; paired differences (claims only if the CI
  excludes 0).
- Comparators with the same data: the tool alone (B2-RA), the image classifier (B3-RA, 5-seed EfficientNet-B0).
