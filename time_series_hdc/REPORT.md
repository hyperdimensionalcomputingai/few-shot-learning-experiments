# Few-Shot Learning Is Prior-Rich Learning: Empirical Study on Synthetic Time-Series HDC

**Controlled study (Experiment A)** investigating how encoder prior structure and fixed-encoder prototype updates govern sample efficiency in Hyperdimensional Computing (HDC).

*All measurements come from 10 independent random seeds (9,000 held-out query evaluations per encoder, learner, and shot count) using `D = 4,096` hypervectors stored in LanceDB as `float16` fixed-size lists and evaluated in `float32` via TorchHD and PyTorch.*

---

## Executive Summary

When an HDC classifier adapts from 1 to 5 labeled examples, where does that apparent sample efficiency actually come from, and how far can smarter prototype updates push accuracy without retraining the encoder?

We tested three fixed encoders on **6 held-out synthetic sensor telemetry classes** (unseen during any pretraining), comparing **naive single-pass additive bundling** against **OnlineHD error-driven prototype refinement** inside the exact same hypervector space:

| Prior regime (fixed encoder, `D = 4,096`) | 1-shot accuracy | 5-shot (naive / refined) | 50-shot (naive / refined) | Refinement lift at `k = 50` |
| :--- | :---: | :---: | :---: | :---: |
| **Unstructured HDC** (random value & position lookup) | 40.0% ± 2.3% | 54.4% / 54.4% | 71.3% / 68.4% | **-2.9 pp** (overfits) |
| **Hand-designed HDC** (correlated levels + temporal n-grams) | **73.1% ± 7.1%** | **84.9% / 85.1%** | **88.6%** / 90.4% | **+1.8 pp** (+4.4 pp centered) |
| **Pretrained neural prior -> HDC** (frozen base CNN + Rademacher) | 72.4% ± 7.2% | 81.1% / 83.8% | 85.0% / **94.6%** | **+9.6 pp** |

*Random chance across 6 balanced novel classes is 16.7%.*

### Four headline takeaways (the *what* and the *why*)

1. **Prior structure sets the low-shot floor.** Even with **50 labeled examples per class** (300 total), an unstructured random-lookup HDC encoder tops out at **71.3%**, failing to match a **single 1-shot example** under either a hand-designed HDC prior (**73.1%**) or a frozen base-pretrained neural prior (**72.4%**). Few-shot HDC is not magic from sparse labels; it is amortized geometry supplied before the first novel sample arrives.
2. **Naive additive bundling hits a ceiling even inside a rich neural space.** Surprisingly, under naive single-pass bundling, the hand-designed HDC encoder *outperforms* the pretrained neural prior at every shot count (**88.6% vs. 85.0%** at `k = 50`). Because the CNN was trained on disjoint base classes, two pairs of novel waveforms land in adjacent, skewed regions of its embedding space. Averaging each class blindly ignores neighboring class boundaries.
3. **Error-driven prototype refinement rescues overlapping classes, but only when the encoder preserved separable structure.** Turning on OnlineHD refinement inside the frozen hypervector space lifts the pretrained neural prior by **+9.6 percentage points** (85.0% to **94.6%** at `k = 50`, jumping +20.5 pp on `Chirp burst` alone). Inside the unstructured encoder, the exact same refinement rule produces **0 updates** through `k = 20` and **hurts** accuracy at `k = 50` (-2.9 pp).
4. **Why refinement fails or stalls is geometric, not algorithmic.** Three distinct mechanisms explain every curve:
   - **Trivial support memorization** in unstructured spaces (100% support accuracy at `k <= 20` starves mistake-driven updates of any error signal).
   - **Narrow-cone anisotropy** in correlated level hypervectors (`within_cos = 0.989`, `between_cos = 0.970`), which shrinks cosine margins to `0.0076` until common-mode centering opens them 43x.
   - **Discriminative boundary tilting** in well-spread neural spaces (`separation_gap = 0.702`), which trades excess margin on easy interior classes (`0.325 -> 0.224`) for precision on colliding boundaries.

---

## 1. Experimental Setup & Headline Curves

To avoid the usual text-classification benchmarks where lexical overlap blurs what the encoder actually supplies, we built a controlled **1D simulated sensor telemetry** benchmark (`signal_length = 96` timesteps). Every window is **per-window z-scored** (zero mean, unit standard deviation, clamped to `[-2.5, 2.5]`) after adding realistic telemetry nuisances: random onset time shifts (up to ±20% of the window), gain scaling (`0.80x` to `1.20x`), width warp (`0.82x` to `1.18x`), baseline drift, and Gaussian sensor noise (`sigma = 0.20`). Per-window z-scoring prevents any encoder from cheating with static DC offsets at the window edges.

We split signal families into two **strictly disjoint** sets:
- **10 Base classes** (low/high sines, upward/downward ramps, step-up, positive/negative single pulses, exponential decay, triangle wave, square burst): used *exclusively* to pretrain Condition 3's compact 1D CNN (10-seed base validation accuracy: **98.2% ± 0.7%**), after which all CNN weights are frozen.
- **6 Novel held-out classes** (never seen during pretraining): `Step drop`, `Double peak`, `Damped ring`, `Dip + recovery`, `Chirp burst`, and `Asymmetric sawtooth`.

![Six held-out novel telemetry classes](./results/figures/01_novel_waveforms.png)

All three encoders map raw 96-step windows into unit-normalized `D = 4,096` hypervectors, which are written to **LanceDB** as `pa.float16()` fixed-size lists and cast back to `torch.float32` upon retrieval before prototype learning:

1. **Unstructured HDC (`unstructured_random`):** Quantizes amplitude into 32 bins mapped to independent random bipolar vectors, binds each timestep to an independent random position vector, and bundles across time. Adjacent values and shifted times are treated as quasi-orthogonal.
2. **Hand-designed HDC (`handcrafted_hdc`):** Deliberately non-strawman domain engineering. Combines correlated level hypervectors for amplitude (32 levels) and local slope (24 levels), shift-invariant local temporal 3-grams built with permutation `ρ` at stride 2, and coarse correlated temporal position (12 level segments) separated by orthogonal role hypervectors.
3. **Pretrained neural prior -> HDC (`neural_projected_hdc`):** Passes each novel waveform through the frozen base-trained 1D CNN (128-d L2-normalized embedding), then projects it into `D = 4,096` using one seeded, fixed Rademacher matrix (`+1` / `-1`).

Holding each encoder frozen, we evaluate two prototype learners across `k = 1, 2, 5, 10, 20, 50` labeled support shots per novel class:
- **Naive additive bundling:** One single-pass bundle per class, normalized to unit length.
- **Error-driven refinement (OnlineHD):** Starts from the naive bundle and runs up to 30 passes over the *support set only*. Whenever a support vector is misclassified (`y_pred != y_true`), it nudges the true prototype toward the sample and the wrongly predicted prototype away, weighted by `1 - cos`.

![Sample-efficiency curves across three prior regimes and two prototype learners](./results/figures/02_sample_efficiency_curves.png)

### Applying the 4-Question Few-Shot Audit

Before diving into the underlying geometry, the table below applies our four evaluation questions to all three experimental systems (alongside a brief comparison to the warehouse robot hazard scenario from earlier work):

| System | 1. Where did the prior structure come from? | 2. What learned from the novel shots? | 3. What changed after the shots arrived? | 4. What remained fixed? |
| :--- | :--- | :--- | :--- | :--- |
| **Unstructured HDC** | Almost none (exact bin-at-exact-index equality only) | Class prototype vectors | 6 bundled prototype hypervectors | Random value and position lookup tables |
| **Hand-designed HDC** | Domain inductive bias: smooth value/slope levels, local temporal `ρ` n-grams, coarse time levels | Class prototype vectors | 6 bundled or error-refined prototypes | Level mappings, role vectors, and n-gram algebra |
| **Pretrained neural -> HDC** | Multi-scale convolutional filters learned on 10 disjoint base waveform families | Class prototype vectors | 6 bundled or error-refined prototypes | Every 1D CNN weight and the seeded Rademacher matrix |
| *Reference: Warehouse robot slip demo* | Hand-designed LiDAR sector, closing-speed, slip-ratio, and drift encoder + routine memory | Hazard & fix prototypes | 1 slip episode bundled into shared memory | Sensor encoder, binding algebra, and safety rules |

---

## 2. The *Why*: Three Mechanisms Behind the Numbers

Recording accuracy curves tells us *what* happened. To build intuition for designing better HDC prototype learners, we need to understand **why** each fixed-encoder geometry responded so differently to additional shots and to error-driven updates.

### Mechanism 1: Trivial support memorization and shift fragility (Unstructured HDC)

At first glance, the Unstructured HDC curve has a puzzling feature: **error-driven refinement makes literally 0 updates at `k = 1, 2, 5, 10, 20`**, and then **reduces** query accuracy by **-2.9 percentage points** at `k = 50` (71.3% down to 68.4%). Why?

![Support memorization gap and time-shift sensitivity](./results/figures/03_mechanism_diagnostics.png)

Look at **Panel A** above and the intrinsic encoder geometry:
- In Unstructured HDC, distinct examples of the *same* novel class have an average pairwise cosine similarity of only **0.075**, barely above unrelated classes at **0.045** (`separation_gap = 0.031`).
- Because every example is nearly orthogonal to every other example in 4,096 dimensions, bundling `k` support vectors into a class prototype leaves each individual support vector with a **self-overlap** of roughly `1 / sqrt(k)` against its own prototype (about `0.22` at `k = 20` and `0.14` at `k = 50`), easily dwarfing rival prototype scores (`~0.04`).
- Consequently, the naive bundle achieves **100.0% support-set accuracy** from `k = 1` through `k = 20` (and **99.8%** at `k = 50`) while generalizing to only **40% to 71%** on unseen queries!

This reveals a fundamental failure mode of fixed-encoder HDC: **in an unstructured high-dimensional space, bundling trivially memorizes the support set, starving mistake-driven refinement of training errors.** Worse, once a tiny trickle of support collisions finally appears at `k = 50` (only 0.2% of support vectors, triggering an average of 45.4 updates), subtracting and adding noisy high-variance vectors tilts the prototype toward those handful of memorized outliers rather than toward the true class distribution, causing held-out accuracy to *drop*.

**Panel B** pinpoints *what* the unstructured encoder threw away: when a waveform arrives with a large onset shift (`|dt| > 0.12`), accuracy drops **-9.5 percentage points** relative to near-centered windows (69.8% down to 60.3% at `k = 20`). Because orthogonal position vectors treat `t = 40` and `t = 41` as unrelated dimensions, the unstructured encoder can only classify shapes that retain broad left-vs-right polarity across the window (`Step drop` and `Dip + recovery` reach 99% at `k = 50`, while localized oscillatory or peaked classes like `Asymmetric sawtooth`, `Chirp burst`, and `Damped ring` stall at 48% to 60%).

---

### Mechanism 2: Narrow anisotropic cones vs. genuine feature ceilings (Hand-designed HDC)

Our hand-designed HDC encoder was built to be a realistic, strong classical baseline, not a strawman. Its smooth value/slope levels and shift-invariant temporal 3-grams pay off immediately:
- **1-shot accuracy jumps +33.1 pp** over Unstructured HDC (40.0% to **73.1%**), matching the pretrained neural prior (72.4%) with **zero pretraining data**.
- Under **naive additive bundling**, it actually **beats the pretrained neural prior at every shot count** (84.9% vs. 81.1% at `k = 5`; 88.6% vs. 85.0% at `k = 50`) and shows far lower seed-to-seed variance (±1.2% vs. ±5.2% at `k = 50`).

Yet when we turn on error-driven refinement, Hand-designed HDC gains only **+1.8 pp** at `k = 50` (88.6% to 90.4%), while needing **454 updates**. Why does it resist refinement?

Measuring the raw hypervector geometry exposes a classic VSA/HDC pathology: **anisotropic cone compression**.
- `within_class_cosine = 0.989`
- `between_class_cosine = 0.970`
- `max_centroid_cosine = 0.998`
- Mean cosine margin over the closest rival prototype: **`0.0076`**

Why are all 6 classes squeezed into a cosine cone narrower than `0.03`? Because correlated level hypervectors share most of their coordinates across middle amplitude and near-zero slope bins. When bundled across 96 timesteps, every window contains a large shared "common-mode" background vector. Two consequences follow:
1. OnlineHD's `(1 - cos)` weighting scales every update step down by ~100x (`1 - 0.99 = 0.01`), forcing hundreds of tiny iterations just to nudge prototypes inside the cone.
2. During early development (smoke check), imposing an arbitrary fixed cosine margin (`margin = 0.10`, over 10x wider than the entire cone!) caused severe prototype collapse (-17.4 pp), proving that **prototype margin thresholds cannot be chosen independently of encoder cone geometry**.

**Diagnostic ablation (Support-set common-mode centering):** To separate *cone geometry* from *encoder feature limits*, we subtracted the mean vector of the `k`-shot support set from every hypervector (`h_centered = normalize(h - h_mean)`) and re-ran both learners at `k = 5, 20, 50`:

| Hand-designed HDC variant (`k = 50`) | Naive acc | Refined acc | Refinement lift | Mean cosine margin | Mean updates |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Uncentered (raw correlated levels) | 88.6% ± 1.2% | 90.4% ± 0.4% | +1.8 pp | 0.0076 | 454.0 |
| **Support-mean centered ablation** | 87.3% ± 0.9% | **91.6% ± 1.3%** | **+4.4 pp** | **0.3015 (40x wider)** | **80.1 (5.7x fewer)** |

![Refinement gain and per-class rescue at k=50](./results/figures/04_refinement_and_ablations.png)

That single ablation splits the Hand-designed HDC ceiling cleanly into two pieces:
1. **Part of the sluggishness was purely geometric:** centering removes the shared quiet-baseline vector, widens margins 40x, slashes refinement updates by 5.7x, and more than doubles refinement's gain (+1.8 pp to +4.4 pp), pushing Hand-designed HDC to **91.6%**.
2. **The remaining gap to 94.6% is a genuine representation ceiling:** even after centering, local stride-2 3-grams have a short receptive field. In the aggregated `k = 50` confusion matrix (1,500 queries per class across 10 seeds), **562 of Hand-designed HDC's errors** come from confusing `Double peak` and `Asymmetric sawtooth` (both combine positive rises with sharp drops in local windows), and another **227 errors** come from `Damped ring` vs. `Chirp burst`. No prototype update can invent a wider multi-scale filter that the encoder never computed.

---

### Mechanism 3: Skewed novel clusters and discriminative boundary tilting (Pretrained Neural -> HDC)

Condition 3 produces the most instructive reversal in the entire experiment:
- **At `k = 1`:** 72.4% (essentially tied with Hand-designed HDC at 73.1%).
- **Under naive additive bundling at `k = 50`:** plateaus at **85.0% ± 5.2%**, *losing* to Hand-designed HDC (88.6%)!
- **Under error-driven refinement at `k = 50`:** surges **+9.6 pp** to **94.6% ± 2.3%**, decisively beating every other condition and cutting cross-seed standard deviation in half!

Why does a strong neural prior look mediocre under naive bundling yet shine under error-driven refinement?
- The 1D CNN was trained to separate **10 base classes**, never the 6 novel classes. Its learned filters spread the 6 novel classes cleanly across the hypersphere (`within_cos = 0.750`, `between_cos = 0.048`, `separation_gap = 0.702`), and its shift invariance is strong (**-1.6 pp** drop from small to large shifts at `k = 20`: 91.9% to 90.3%).
- However, because the CNN was never optimized for the *novel* boundaries, two novel pairs inherit shared base-feature activations (`max_centroid_cos = 0.842`):
  - **`Chirp burst` vs. `Damped ring`:** Under naive bundling at `k = 50`, **335 of 1,500** `Chirp burst` queries are misclassified as `Damped ring` (accuracy: **75.2%**).
  - **`Asymmetric sawtooth` vs. `Double peak`:** **365 of 1,500** `Asymmetric sawtooth` queries are misclassified as `Double peak` (accuracy: **72.5%**).
- Because the clusters *are* linearly separable inside the frozen 128-d (projected to 4,096-d) space, error-driven prototype updates simply **tilt the two neighboring prototypes away from their shared boundary**:
  - `Chirp burst` jumps from **75.2% to 95.7%** (+20.5 pp; `Chirp -> Damped ring` errors fall from 335 to 54).
  - `Asymmetric sawtooth` jumps from **72.5% to 86.2%** (+13.7 pp; errors to `Double peak` drop from 365 to 196).
  - `Double peak` jumps from **79.9% to 90.7%** (+10.9 pp).
  - `Step drop` jumps from **91.1% to 99.2%** (+8.1 pp).

Notice one subtle diagnostic in the summary table: as Condition 3's accuracy rises from 85.0% to 94.6%, its **average** cosine margin across all queries actually *decreases* from **0.325 to 0.224**. That is the geometric signature of moving from a **generative centroid** (naive bundle, which maximizes average similarity to the center of each class) to a **discriminative prototype** (OnlineHD, which sacrifices unneeded cosine margin on easy interior examples to carve a clean separating hyperplane between overlapping neighbors).

---

## 3. Practical Intuitions for Building Better HDC Prototype Learners

Stepping back from the numbers, five concrete engineering lessons emerge for anyone building prototype-based HDC systems:

1. **Audit encoder geometry before tuning the prototype learner.** Compute three numbers on a small validation set before touching learning rates: `within_class_cosine`, `between_class_cosine`, and `support_accuracy` under naive bundling.
   - If `within_class_cosine` is near `between_class_cosine` *and* near zero (Unstructured HDC), prototype refinement will starve or overfit; **fix the encoder**.
   - If both cosines sit above `0.95` (Hand-designed HDC), you have a **narrow-cone anisotropy** problem; **center your hypervectors** before refining or thresholding.
   - If `separation_gap` is wide but `max_centroid_cosine` is high (Pretrained Neural -> HDC), naive bundling is leaving major accuracy on the table; **error-driven refinement will pay off strongly**.
2. **Never trust 1-shot or 2-shot rankings to predict 20-shot or 50-shot behavior.** At `k = 1`, naive bundling and mistake-driven refinement are mathematically identical (each prototype equals its single support example, giving 100% support accuracy and 0 updates). The divergence only appears once enough shots arrive (`k >= 5`) for rival classes to collide on the support set.
3. **Subtract the common-mode mean when using correlated level hypervectors.** Correlated level vectors are wonderful for encoding continuity without neural pretraining, yet bundling across many quiet timesteps builds a massive shared background component. Subtracting the support-set mean is a one-line, label-free operation that widened our Hand-designed HDC margin by **40x**, reduced refinement work by **5.7x**, and added **+1.2 pp** to final accuracy.
4. **Be cautious with fixed similarity thresholds across different encoders.** Any gating rule (such as an inner/outer sphere threshold for deciding when to update a prototype) must be calibrated to the encoder's actual similarity scale (`0.008` margin in an uncentered level encoder vs. `0.30` after centering or neural projection). Better yet, center or standardize similarity distributions before applying static gates.
5. **Bipolar sign quantization and `float16` storage are nearly free when the prior is strong.** Projecting frozen neural embeddings with a fixed Rademacher matrix and snapping every coordinate to `{-1, +1}` preserved accuracy within **0.2 pp** (94.4% vs. 94.6% at `k = 50`) while converging in **4.5x fewer refinement updates**, and storing `D = 4,096` hypervectors as `float16` in LanceDB preserved **100.0%** exact prediction agreement.

---

## 4. Detailed Methodology, Full Tables & Verification

### Mathematical Formulation

All encoders output unit-normalized hypervectors `h` in `R^D` (`D = 4,096`, `torch.float32`). Following HDC notation, `⊗` denotes elementwise MAP binding, `⊕` (and `⨁`) denotes elementwise bundling, and `ρ` denotes cyclic coordinate permutation.

**Condition 1 (Unstructured HDC):** Each timestep amplitude `x_t` is quantized to bin `b(x_t) in {0, ..., 31}` and mapped to an independent random bipolar vector `h_{\mathrm{val}, b}`, bound to an independent random timestep vector `h_{\mathrm{pos}, t}`:

```math
h_{\mathrm{unstructured}}(x)
= \operatorname{normalize}\!\left(
  \bigoplus_{t=0}^{T-1} h_{\mathrm{pos}, t} \otimes h_{\mathrm{val}, b(x_t)}
\right)
```

**Condition 2 (Hand-designed HDC):** Uses correlated level hypervectors `h_{\mathrm{lvl}}` for amplitude (32 levels), `h_{\mathrm{diff}}` for first difference `Delta x_t = x_t - x_{t-1}` (24 levels), and `h_{\mathrm{cpos}}` for 12 coarse temporal segments, combining shift-invariant stride-2 temporal 3-grams with coarse temporal profiles via four orthogonal role hypervectors:

```math
h_{\mathrm{vgram}} = \operatorname{normalize}\!\left(
  \bigoplus_{t=0}^{T-5} h_{\mathrm{lvl}}(x_t) \otimes \rho\!\left(h_{\mathrm{lvl}}(x_{t+2})\right) \otimes \rho^2\!\left(h_{\mathrm{lvl}}(x_{t+4})\right)
\right)
```

```math
h_{\mathrm{dgram}} = \operatorname{normalize}\!\left(
  \bigoplus_{t=0}^{T-5} h_{\mathrm{diff}}(\Delta x_t) \otimes \rho\!\left(h_{\mathrm{diff}}(\Delta x_{t+2})\right) \otimes \rho^2\!\left(h_{\mathrm{diff}}(\Delta x_{t+4})\right)
\right)
```

```math
h_{\mathrm{handcrafted}}(x) = \operatorname{normalize}\!\left(
  (h_{\mathrm{r1}} \otimes h_{\mathrm{vgram}})
  \oplus (h_{\mathrm{r2}} \otimes h_{\mathrm{dgram}})
  \oplus (h_{\mathrm{r3}} \otimes h_{\mathrm{cval}})
  \oplus (h_{\mathrm{r4}} \otimes h_{\mathrm{cdiff}})
\right)
```

**Condition 3 (Pretrained neural prior -> HDC):** A 3-block 1D CNN (`32 -> 64 -> 96` channels, kernels `7, 5, 5`, BatchNorm, ReLU, MaxPool, concatenated global mean+max pooling, 2-layer MLP to `d = 128`) is trained strictly on the 10 disjoint base classes (240 train / 60 val windows per class, 25 epochs, Adam `lr = 2e-3`). After freezing all weights, L2-normalized embedding `z = f_{\mathrm{CNN}}(x)` is projected by one seeded fixed Rademacher matrix `R` with entries in `{-1, +1}` scaled by `1 / sqrt(128)`:

```math
h_{\mathrm{neural}}(x) = \operatorname{normalize}\!\left(R z\right), \qquad R \in \left\{-\frac{1}{\sqrt{d}}, +\frac{1}{\sqrt{d}}\right\}^{D \times d}
```

**Prototype learners:** Given `k` support hypervectors per novel class `c`, naive additive bundling computes:

```math
h_{\mathrm{proto}, c} = \operatorname{normalize}\!\left(\bigoplus_{i \in S_c} h_i\right)
```

Error-driven refinement initializes each prototype from the naive bundle and iterates up to 30 epochs over the support set. Whenever support sample `h_i` of true class `c` is misclassified as rival class `c'` (`s_{c'} >= s_c`), prototypes update via OnlineHD similarity weighting (`eta = 0.50`, stopping early once a pass makes zero mistakes):

```math
h_{\mathrm{proto}, c} \leftarrow h_{\mathrm{proto}, c} \oplus \eta (1 - s_c) h_i,
\qquad
h_{\mathrm{proto}, c'} \leftarrow h_{\mathrm{proto}, c'} \ominus \eta (1 - s_{c'}) h_i
```

### Complete 10-Seed Quantitative Summary

| Encoder | Learner | Shots (`k`) | Query Acc (mean ± SD) | Support Acc | Mean Margin | Updates | Small Shift (`<=0.08`) | Large Shift (`>0.12`) |
| :--- | :--- | ---: | :---: | :---: | :---: | ---: | :---: | :---: |
| Unstructured HDC | Naive | 1 | 40.0% ± 2.3% | 100.0% | -0.0054 | 0.0 | 44.0% | 35.7% |
| Unstructured HDC | Naive | 2 | 46.1% ± 2.9% | 100.0% | 0.0030 | 0.0 | 50.2% | 41.7% |
| Unstructured HDC | Naive | 5 | 54.4% ± 2.5% | 100.0% | 0.0172 | 0.0 | 58.3% | 49.7% |
| Unstructured HDC | Naive | 10 | 59.8% ± 1.4% | 100.0% | 0.0287 | 0.0 | 64.3% | 54.9% |
| Unstructured HDC | Naive | 20 | 65.8% ± 2.1% | 100.0% | 0.0364 | 0.0 | 69.8% | 60.3% |
| Unstructured HDC | Naive | 50 | 71.3% ± 1.4% | 99.8% | 0.0427 | 0.0 | 76.1% | 65.3% |
| Unstructured HDC | Error-driven | 50 | 68.4% ± 3.8% | 100.0% | 0.0368 | 45.4 | 72.5% | 62.9% |
| Hand-designed HDC | Naive | 1 | 73.1% ± 7.1% | 100.0% | 0.0056 | 0.0 | 77.3% | 67.5% |
| Hand-designed HDC | Naive | 2 | 78.8% ± 5.7% | 100.0% | 0.0065 | 0.0 | 81.2% | 75.4% |
| Hand-designed HDC | Naive | 5 | 84.9% ± 1.8% | 96.0% | 0.0072 | 0.0 | 87.8% | 80.9% |
| Hand-designed HDC | Naive | 10 | 87.0% ± 1.5% | 94.0% | 0.0075 | 0.0 | 88.0% | 85.4% |
| Hand-designed HDC | Naive | 20 | 88.0% ± 1.3% | 91.6% | 0.0075 | 0.0 | 89.2% | 85.8% |
| Hand-designed HDC | Naive | 50 | 88.6% ± 1.2% | 90.4% | 0.0076 | 0.0 | 90.0% | 86.5% |
| Hand-designed HDC | Error-driven | 5 | 85.1% ± 1.6% | 98.7% | 0.0072 | 18.0 | 87.8% | 81.3% |
| Hand-designed HDC | Error-driven | 10 | 87.3% ± 1.4% | 98.5% | 0.0075 | 58.2 | 88.2% | 85.8% |
| Hand-designed HDC | Error-driven | 20 | 88.4% ± 1.1% | 98.6% | 0.0075 | 169.3 | 90.0% | 85.8% |
| Hand-designed HDC | Error-driven | 50 | 90.4% ± 0.4% | 98.5% | 0.0076 | 454.0 | 91.6% | 88.5% |
| Pretrained neural -> HDC | Naive | 1 | 72.4% ± 7.2% | 100.0% | 0.2468 | 0.0 | 74.7% | 69.3% |
| Pretrained neural -> HDC | Naive | 2 | 77.1% ± 5.7% | 90.8% | 0.2665 | 0.0 | 78.7% | 74.0% |
| Pretrained neural -> HDC | Naive | 5 | 81.1% ± 4.8% | 89.0% | 0.3006 | 0.0 | 83.0% | 77.8% |
| Pretrained neural -> HDC | Naive | 10 | 82.4% ± 5.2% | 85.7% | 0.3135 | 0.0 | 84.6% | 78.8% |
| Pretrained neural -> HDC | Naive | 20 | 84.7% ± 5.2% | 84.6% | 0.3198 | 0.0 | 86.5% | 81.9% |
| Pretrained neural -> HDC | Naive | 50 | 85.0% ± 5.2% | 84.9% | 0.3249 | 0.0 | 86.5% | 82.3% |
| Pretrained neural -> HDC | Error-driven | 2 | 78.3% ± 6.5% | 98.3% | 0.2619 | 14.4 | 80.2% | 75.3% |
| Pretrained neural -> HDC | Error-driven | 5 | 83.8% ± 4.7% | 98.3% | 0.2742 | 42.7 | 85.8% | 80.9% |
| Pretrained neural -> HDC | Error-driven | 10 | 89.0% ± 3.4% | 98.0% | 0.2648 | 84.9 | 89.8% | 87.0% |
| Pretrained neural -> HDC | Error-driven | 20 | 91.4% ± 3.0% | 97.3% | 0.2458 | 221.4 | 91.9% | 90.3% |
| Pretrained neural -> HDC | Error-driven | 50 | **94.6% ± 2.3%** | 97.3% | 0.2244 | 502.7 | **95.0%** | **93.8%** |

*(For `Unstructured HDC`, `k = 1..20` error-driven rows are omitted because 0 updates occurred and all metrics match naive bundling identically. Full per-seed rows are saved in `results/experiment_a_raw.parquet`.)*

### Intrinsic Encoder Geometry (Measured Before Any Prototype Learning)

| Encoder | Within-class cosine | Between-class cosine | Separation gap | Mean centroid cosine | Max centroid cosine |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Unstructured HDC | 0.075 ± 0.002 | 0.045 ± 0.002 | 0.031 ± 0.001 | 0.587 | 0.879 |
| Hand-designed HDC | 0.989 ± 0.001 | 0.970 ± 0.001 | 0.019 ± 0.001 | 0.981 | 0.998 |
| Pretrained neural -> HDC | 0.750 ± 0.051 | 0.048 ± 0.067 | **0.702 ± 0.045** | 0.065 | 0.842 |

### Verification Checks: LanceDB `float16` Storage & Bipolar Sign Projection

**1. LanceDB `pa.float16()` storage fidelity (30 tables, 1,260 hypervectors each):**

| Encoder | Worst max abs coordinate error | Mean abs coordinate error | Worst min cosine fidelity | Prediction agreement vs. `float32` (`k = 10`) |
| :--- | :---: | :---: | :---: | :---: |
| Unstructured HDC | `3.05e-5` | `2.25e-6` | `0.999997` | **100.0% (min 100.0%)** |
| Hand-designed HDC | `1.53e-5` | `2.18e-6` | `0.999999` | **100.0% (min 100.0%)** |
| Pretrained neural -> HDC | `3.05e-5` | `2.20e-6` | `1.000000` | **100.0% (min 100.0%)** |

Storing 4,096-d hypervectors in `float16` cuts storage footprint in half relative to `float32` with zero change in classification decisions across every seed and encoder.

**2. Bipolar sign-quantized Rademacher projection (`sign(R z)` in `{-1, +1}^D`):**

| Shots (`k`) | Continuous `R z` (naive / refined) | Bipolar `sign(R z)` (naive / refined) | Bipolar mean updates (vs. continuous) |
| ---: | :---: | :---: | :---: |
| 1 | 72.4% / 72.4% | 72.2% / 72.2% | 0.0 (vs. 0.0) |
| 5 | 81.1% / 83.8% | 82.1% / 84.4% | 5.0 (vs. 42.7) |
| 20 | 84.7% / 91.4% | 85.8% / 90.9% | 39.0 (vs. 221.4) |
| 50 | 85.0% / 94.6% | 86.2% / **94.4%** | **111.0** (vs. 502.7) |

Bipolarizing the projected neural hypervectors preserves accuracy within 0.2 pp while cutting OnlineHD updates by **4.5x** and slightly improving naive bundling (+1.2 pp at `k = 50`), likely because sign clipping dampens extreme coordinate outliers in the CNN embedding.

### Scope Boundaries & Limitations

- **Synthetic domain:** These waveforms are designed to isolate shift, noise, and local-vs-multi-scale shape priors cleanly. Real sensor streams (ECG, industrial vibration, IMU) introduce irregular sampling, multi-channel coupling, and non-stationary drift not modeled here.
- **Clean support streams only:** Experiment A evaluates clean, balanced labeled support sets. Noisy, mislabeled, or bursty streams (where threshold-gated prototype updates become essential) are intentionally outside this study's scope.
- **Frozen encoders only:** We held all three encoders fixed to isolate prior structure and prototype updates. Unlocking the encoder itself (as in TrainableHD or fine-tuned neural backbones) changes the representation space rather than refining inside it.

### Reproducing This Report

```bash
# 1. Verify environment, TorchHD ops, and LanceDB float16 round-trip (1 seed, ~20s)
uv run python time_series_hdc/scripts/01_smoke_check.py

# 2. Run full 10-seed sweep and save Parquet/JSON results (~3 min on CPU)
uv run python time_series_hdc/scripts/02_run_experiment.py

# 3. Regenerate all four ggplot-styled figures in time_series_hdc/results/figures/
uv run python time_series_hdc/scripts/03_plot_results.py
```

Key repository artifacts:
- `src/time_series_hdc/config.py` (documented run parameters)
- `src/time_series_hdc/signals.py` (10 base + 6 novel synthetic telemetry families)
- `src/time_series_hdc/encoders.py` (Unstructured HDC, Hand-designed HDC, Pretrained CNN -> Rademacher HDC)
- `src/time_series_hdc/storage.py` (explicit PyArrow `pa.float16()` LanceDB table read/write)
- `src/time_series_hdc/prototypes.py` (naive additive bundling, OnlineHD refinement, geometry diagnostics)
- `results/experiment_a_raw.parquet`, `results/experiment_a_summary.parquet`, `results/diagnostics.json`, `results/config.json`
