# Journal Experiments: Implementation Guide

**For:** Christian Green
**Maintainer:** Mostafa Milani
**Branch:** `journal` (never commit to `main`)

This page is your starting point for the experiments of the journal version of PrivCI. It explains the ideas you need, what to build, which experiments to run, and how to report results. Read Part I before writing code. Parts II–V are the work plan.

The workshop code in this repository (`src/privci/`, `src/scripts/`, `config/`) stays as it is, so the workshop results remain reproducible. New code goes in a new package, `src/privci_j/` (Section 7).

---

## Contents

- **Part I: Background**
  1. Differential privacy in five minutes
  2. Marginal-based private synthesis
  3. Conditional independence (CI) constraints
  4. Three ways to enforce a CI
  5. Structural enforcement: the admission test
  6. Why the choice matters: proxies, structure and noise
- **Part II: What to build**
  7. Repository layout
  8. Constraint specification
  9. Admission indices
  10. Methods and baselines
  11. Post-release repair (decoupling)
- **Part III: Benchmarks and measures**
  12. Benchmarks
  13. Evaluation measures
- **Part IV: Experiments**
  14. Experiment list (E0–E9)
  15. Plots
- **Part V: Logistics**
  16. Output format and reproducibility
  17. Known issues in the current code
  18. Milestones
  19. Reading list
  20. Glossary

---

# Part I: Background

## 1. Differential privacy in five minutes

A randomized algorithm is **differentially private (DP)** if its output distribution barely changes when one record is added to or removed from the input table. Two parameters control "barely": ε (smaller means more private) and δ (a tiny failure probability; we use δ = 1e-9).

Throughout, we account for privacy with **zero-concentrated DP (zCDP)**, which has one parameter ρ. The repository already converts (ε, δ) to ρ with `cdp_rho` in `src/privci/ppgm/mechanisms/cdp2adp.py`.

There are three building blocks, and all our synthesizers are combinations of them:

| Block | What it does | zCDP cost |
|---|---|---|
| **Gaussian mechanism** | Releases a count table plus Gaussian noise with standard deviation σ. | 1/(2σ²) per table |
| **Exponential mechanism** | Picks one item from a candidate list, preferring high-scoring items. The probability of an item is proportional to exp(ε·score/(2·Δ)), where Δ bounds how much one record can change a score. | ε²/8 per selection |
| **Post-processing** | Any computation on DP outputs that does not look at the data again. | Free |

**Composition:** costs add up. A synthesizer is given a total ρ and spends it across its steps. Every private step must be recorded in a **budget ledger** (Section 16), and the ledger must sum to at most ρ.

**Golden rule:** any quantity computed from the real data and used to make a decision (scores, choices, stopping rules) must go through a DP mechanism and be charged. The one exception is the **admission test** (Section 5): it uses only public information (the constraint and the structure chosen so far), so it is free.

## 2. Marginal-based private synthesis

A **marginal** on a set of attributes (a **scope**) is the table of counts of every combination of their values. The pair {gender, income} has a 2×2 marginal. The most successful private synthesizers for tables follow **select → measure → reconstruct → sample**:

1. **Select** a few informative scopes, privately (exponential mechanism).
2. **Measure** their marginals with Gaussian noise.
3. **Reconstruct** a probability distribution from the noisy tables. Our methods use **Private-PGM** for this step; the repository vendors it under `src/privci/ppgm/`.
4. **Sample** synthetic records from that distribution.

What Private-PGM does (you need this to understand the guarantees):

- The noisy tables disagree with each other and may contain negative counts. Private-PGM finds **one** valid distribution whose marginals best match all noisy tables, trusting less noisy tables more.
- The distribution has the form P(v) ∝ ∏ψ_r(v_r): one **factor** ψ_r per measured scope r. Only these factors are learned.
- To compute marginals of this product efficiently, Private-PGM internally builds a **junction tree**. This step (triangulation) may add "fill-in" edges, but only for calculation. The junction-tree tables are products of the learned factors, so **the model never gets interactions beyond the measured scopes.**

The synthesizers we use:

| Method | Selection | Where in the repo |
|---|---|---|
| **MST** | Builds a maximum spanning *tree* of attribute pairs; measures all 1-way marginals and the tree's 2-way marginals. | `ppgm/mechanisms/mst.py`, used by `generate.py` |
| **AIM** | Adaptive. Each round it selects the marginal (often 3-way) that the current model gets most wrong, measures it, refits, and anneals the budget. | `ppgm/mechanisms/aim.py` |
| **PrivBayes** | Builds a Bayesian network (DAG): adds one attribute at a time with a small parent set, measures each family's table, and derives conditional probability tables. | Not in the repo; see Section 10 |
| **PrivMRF** | Builds an auxiliary graph from noisy pair scores and proposes scopes inside its cliques. | Stretch goal; external code |

## 3. Conditional independence (CI) constraints

**Running example (hiring).**

| Attribute | Role |
|---|---|
| S | Gender (protected attribute) |
| O | Hired (outcome) |
| A | Qualifications (admissible) |
| W | Neighbourhood (a **proxy**) |

The release policy requires **S ⊥ O | A**: among applicants with the same qualifications, gender carries no information about hiring. In the real data, W depends on S (residential patterns) and O depends on W (recruiters favour some neighbourhoods). So the data **violate** the constraint through W, and the synthesizer must remove this dependence.

**Definitions.** A constraint is X ⊥ Y | Z, where X and Y are the **endpoints** (sets of attributes) and Z is the **conditioning set**. The remaining attributes, W = everything else, are the **free attributes**.

The **conditional mutual information** CMI(X;Y|Z) measures the violation. It is ≥ 0, and = 0 exactly when the constraint holds. With entropies H:

    CMI(X;Y|Z) = H(X,Z) + H(Y,Z) - H(X,Y,Z) - H(Z)

`src/privci/independence.py` already contains several CMI implementations; use one tested function everywhere.

**Two levels of "satisfies the constraint":**

- **Model level.** The fitted distribution P̂ has CMI exactly 0, up to floating point. This is what our methods guarantee.
- **Table level.** A finite sample from P̂ always shows a small positive empirical CMI, from sampling noise alone. Its typical size is about (degrees of freedom)/(2·N_synthetic). Always report the model-level and table-level values side by side.

## 4. Three ways to enforce a CI

| Enforcement point | Idea | Our implementation |
|---|---|---|
| **1. Structural** | Only measure and fit scopes that make the constraint hold for **any** parameter values. | PrivCI-MST, PrivCI-AIM, PrivCI-PrivBayes (ours) |
| **2. Constrained reconstruction** | Measure normally, but fit the model subject to (or penalized by) the constraint. | PrivCIR (already in the repo, `src/privci/privcir.py`) |
| **3. Post-release repair** | Run an unconstrained synthesizer, then transform its output so that the constraint holds. This is post-processing, so it is free. | Decoupling (Section 11) |

The paper's central question is **which enforcement point works best, when, and why**. The experiments must answer it.

## 5. Structural enforcement: the admission test

**Scope graph.** Draw one node per attribute and connect two attributes if some measured scope contains both. For example, scopes {S,A} and {A,O} give the path S – A – O.

**Separation.** Z *separates* X and Y in a graph if, after deleting the Z nodes, no connected component contains both an X node and a Y node. **Key fact:** if Z separates X and Y in the scope graph of the fitted model, then the model satisfies X ⊥ Y | Z, whatever the factor values are.

**Admission test (undirected models: MST, AIM, PrivMRF).** Before a candidate scope can be selected, ask: would Z still separate X and Y if I added this scope? If not, the candidate is removed from the candidate list **before** the exponential mechanism runs.

Example with S ⊥ O | A, after admitting {S,A}, {A,O} and {S,W}:

| Candidate | After deleting A, it connects | Decision |
|---|---|---|
| {S,O,A} | S and O directly | reject |
| {W,O} | W, which is on S's side, with O | reject |
| {W,O,A} | still W with O (adding A does not help) | reject |
| {W,A} | only S's side | admit |

The test is fast with a **union–find** structure: keep the components of "scope graph minus Z", with two flags per component (contains X? contains Y?). A candidate is rejected if the components it would merge include both flags. Section 9 gives the algorithm.

**Directed models (PrivBayes) use d-separation instead.** In a DAG, a path S → W ← O (W is a **collider**, a common child) is **blocked** unless W, or one of W's descendants, is in the conditioning set. So a Bayesian network can keep W related to **both** S and O and still satisfy S ⊥ O | A. The undirected test would wrongly reject this, because S, W and O form one family. The directed admission test therefore checks d-separation. Use `networkx.is_d_separator(G, X, Y, Z)` (available in networkx ≥ 3.3; the repo has 3.5).

**Important implementation rule:** every scope that ends up in the fitted model must pass the test. This includes scopes from initialization and any scope a method adds outside its main loop (PrivMRF's initial scopes are the main risk). The test result for the final model is verified in E0 by computing the model-level CMI (Section 13).

## 6. Why the choice matters: proxies, structure and noise

This section gives the intuition the experiments must test. Mostafa will explain the formal results.

- **Repair cost.** Any method that makes the data satisfy the constraint must lose some fidelity. The smallest possible loss (in KL divergence) is exactly CMI(X;Y|Z) of the data. The repair that achieves it is the "optimal repair" of Section 11.
- **Price of structure.** In an undirected structure, each free attribute must end up on X's side or on Y's side of the separation. A proxy such as W is related to both sides, so one of its relationships is lost: W–O in the example. Undirected structural enforcement therefore costs more than the optimal repair. The difference is caused by proxies. A free attribute related to only one side costs nothing.
- **Directed structure** can avoid this cost for one constraint by making proxies colliders, keeping both relationships.
- **Price of noise.** Structural enforcement spends the privacy budget only on allowed marginals. Repair after release spends part of the budget on dependencies that the repair then removes. With strict privacy (small ε) or small data, noise dominates and structure tends to win. With generous privacy and strong proxies, repair (or directed structure) tends to win. The relevant knob combines both: roughly **ρ × N²**.
- **Several constraints.** Repair has no exact recipe for several constraints, and fixing one can re-break another. Structural enforcement still guarantees all of them.

---

# Part II: What to build

## 7. Repository layout

Create this package (adjust names if needed, but keep the module boundaries):

    src/privci_j/
      __init__.py
      constraints.py      # CISpec, loading from YAML, validation
      admission.py        # SepIndex (union-find), DSepIndex (d-separation), brute-force checkers for tests
      ledger.py           # privacy budget ledger
      models.py           # helpers: model marginals, exact model CMI, sampling
      repair.py           # optimal repair Q*, simple decoupling, sequential multi-CI repair
      methods/
        base.py           # common interface (below)
        mst.py            # MST and PrivCI-MST (refactor of src/privci/privcig.py)
        aim.py            # AIM and PrivCI-AIM (from ppgm/mechanisms/aim.py)
        privbayes.py      # PrivBayes and PrivCI-PrivBayes
        prefair.py        # wrapper around src/privci/prefair
        privcir.py        # wrapper around src/privci/privcir.py
        privmrf.py        # stretch goal
      benchmarks/
        real.py           # the five datasets (reuse preprocess.py outputs)
        multi_ci.py       # several-constraint variants
        data_quality.py   # injected-corruption scenarios
        synthetic.py      # controlled generator
      metrics/
        fidelity.py  constraint.py  downstream.py  structure.py  theory.py
      run.py              # config-driven runner -> results/journal/*.csv + structures/*.json
      plots/              # one script per figure family (Section 15)
    config/journal/*.yaml
    tests/journal/        # pytest tests (E0)

**Common method interface.** Every method, ours and the baselines, implements:

    class Synthesizer:
        def fit(self, data, domain, constraints, rho, seed) -> "FitResult"

    FitResult:
        model           # object with .marginal(attrs) -> numpy array (exact, from the fitted model)
        sample(n)       # -> pandas DataFrame in the original (decoded) domain
        structure       # dict: scopes / edges / DAG parents, side assignment, rejected-candidate counts
        ledger          # list of (operation, rho_cost)
        timings         # dict of seconds per phase

For Private-PGM models, `model.marginal(attrs)` is `est.project(attrs).datavector()` (as in `privcig.py`), reshaped and normalized. Repair baselines wrap another method and transform its output.

## 8. Constraint specification

The current config has two inconsistent descriptions of the constraint (Section 17, issue 1). Use one format everywhere, for generation and evaluation:

    datasets:
      adult:
        roles:
          outcome: [income]
          protected: [gender]
          admissible: [occupation, educational-num, hours-per-week]
        constraints:
          - name: main
            X: [gender]
            Y: [income]
            Z: [occupation, educational-num, hours-per-week]

Rules:

- X, Y and Z are pairwise disjoint, and X and Y are nonempty.
- The main constraint for the fairness datasets is **protected ⊥ outcome | admissible**. For COMPAS, admissible is empty, so the constraint is race ⊥ is_recid.
- Several-constraint variants list more entries under `constraints:` (Section 12, B2).
- Write a validator that fails loudly on unknown attributes, overlapping sets or empty endpoints.

## 9. Admission indices

**SepIndex (undirected, one per constraint):**

    init(V, X, Y, Z):
        union-find over V \ Z; flagX[v] = v in X; flagY[v] = v in Y
    admits(scope):
        R = { find(v) : v in scope \ Z }
        return not ( any(flagX[c] for c in R) and any(flagY[c] for c in R) )
    commit(scope):
        R = { find(v) : v in scope \ Z }
        merge all components in R; the merged component gets OR of their flags

For several constraints, keep one index per constraint. A scope is admitted only if **all** indices admit it, and it is then committed to all. If a method picks a batch of scopes at once, test the batch by committing to a copy.

**DSepIndex (directed):** store the current DAG as a `networkx.DiGraph`. `admits((child, parents))` adds the arcs tentatively, checks `nx.is_d_separator(G, X, Y, Z)` for every constraint, and removes them again. Adding a new attribute with no parents is always admissible, so PrivBayes can never get stuck.

**Tests (E0):** compare SepIndex against a brute-force checker (build the scope graph, delete Z, check components) on thousands of random scope sequences. Compare DSepIndex against `pgmpy`'s d-separation on random DAGs.

## 10. Methods and baselines

| Name | Type | Notes |
|---|---|---|
| `MST` | Unconstrained | Vendored `ppgm/mechanisms/mst.py`. |
| `PrivCI-MST` | Structural (ours) | Refactor `privcig.select_edges_mst`: replace `violates_fairness` (exponential path enumeration) with SepIndex. Same semantics, much faster. Keep the cycle check (a separate union-find on all attributes). |
| `AIM` | Unconstrained | Vendored `ppgm/mechanisms/aim.py`. Workload: all 3-way marginals with equal weights (AIM default); use 2-way if 3-way is too slow. |
| `PrivCI-AIM` | Structural (ours) | In AIM's round loop, filter the candidate list with SepIndex **before** the size check and the exponential mechanism, and commit the selected scope. Also commit the initial 1-way scopes. Log the number of rejected candidates per round. |
| `PrivCI-AIM-planned` | Ablation | Choose the side of every free attribute **before** running, by a minimum cut on public weights (workload weights). Then run AIM restricted to scopes that do not cross the chosen sides. Implement after `PrivCI-AIM` works; Mostafa will give details. |
| `PrivBayes` | Unconstrained | Recommended: start from DataSynthesizer's PrivBayes (`pip install DataSynthesizer`, module `DataSynthesizer.lib.PrivBayes`). It uses pure ε-DP with Laplace noise; record its accounting as ε and convert to ρ for comparison (ρ = ε²/2), or rewrite the measurement step with Gaussian noise. Use degree k = 2 or 3. |
| `PrivCI-PrivBayes` | Structural (ours) | Filter the (child, parent-set) candidates with DSepIndex before the exponential mechanism. If no candidate of size k is admissible for an attribute, allow smaller parent sets. |
| `PrivCI-PrivBayes-moral` | Ablation | Same, but check undirected separation in the moral graph (connect each child to its parents and the parents to each other). Should reject collider placements and lose utility. |
| `PreFair-G` | Prior work | `src/privci/prefair` (`mst_fair_greedy.py`). PreFair-E (`mst_fair_optimal.py`) only on small datasets. |
| `PrivCIR` | Constrained reconstruction | `src/privci/privcir.py` (CI-regularized fitting). Use the workshop parameters. |
| `<method>+Repair` | Post-release repair | Any unconstrained method followed by the optimal repair (Section 11). Main repair baseline. |
| `<method>+Decouple` | Post-release repair | Any unconstrained method followed by simple decoupling (Section 11). Secondary. |
| Wrong-graph ablations | Certification ablation | (a) PrivCI-AIM that only rejects scopes containing both an X and a Y attribute; (b) PrivCI-AIM that checks the triangulated (junction-tree) graph instead of the scope graph. (a) should violate the constraint; (b) should satisfy it but reject more candidates. |
| `PrivMRF`, `PrivCI-PrivMRF` | Stretch | External code (`github.com/caicre/PrivMRF`). Filter its initial and refinement scopes with SepIndex. |

**Non-private references** (no DP; used to explain results):

- `Real`: the training data itself.
- `OptRepair(Real)`: the optimal repair applied to the real data. This is the best any constrained method could hope for.
- `ChowLiu`: the best unconstrained tree, using mutual-information weights.
- `ChowLiu-CI`: the best tree satisfying the constraint. For d ≤ 8, use exhaustive search; the existing `optimal_fair_tree` in `src/privci/generate.py` enumerates trees with Prüfer sequences. For larger d, use a matroid-intersection routine; Mostafa will provide pseudocode.
- `BestSplit`: for each assignment of the free attributes to X's side (L) or Y's side (R), compute CMI(L;R|Z) on the real data and take the minimum. Use exhaustive search when there are ≤ 16 free attributes; otherwise ask.

## 11. Post-release repair (decoupling)

Both repairs operate on a synthetic **table** (a DataFrame) and use no private data, so they are free post-processing. Implement them in `repair.py` and unit-test them on small exact distributions.

**Optimal repair** (main baseline), for one constraint X ⊥ Y | Z with free attributes W:

    Q*(x, y, z, w) = P(z) · P(x | z) · P(y | z) · P(w | x, y, z)

Table-based implementation, given a synthetic table T with n rows:

1. For each output row: draw z from the empirical P(z) of T, draw x from the rows of T with that z, and draw y independently from the rows of T with that z.
2. For W, copy the W-values of a random row of T with the same (x, y, z).
3. If no row of T has that (x, y, z), fall back to rows with the same (x, z), then to rows with the same z. Log how often each fallback happens.

Check: on an exact small distribution, CMI(Q*) = 0 and KL(P ‖ Q*) = CMI(P).

**Simple decoupling** (secondary baseline):

1. Within each value of z, randomly permute the Y columns across rows.
2. Free attributes either stay attached to the X columns or move with the Y columns. Use the side assignment of `BestSplit` by default.

This reproduces the "pick a side" behaviour of undirected structure without any privacy noise, so comparing `+Repair` and `+Decouple` isolates the price of structure.

**Several constraints:** apply the repair for each constraint in turn, in a fixed order, then report the remaining CMI of **every** constraint. Repeating the cycle 3 times is optional. There is no guarantee, and that is part of what we want to show. Do **not** use OTClean.

---

# Part III: Benchmarks and measures

## 12. Benchmarks

**B1. Real fairness datasets** (existing preprocessing; reuse `privci.preprocess`):

| Dataset | Rows × cols | X (protected) | Y (outcome) | Z (admissible) |
|---|---|---|---|---|
| Adult | 48,842 × 7 | gender | income | occupation, educational-num, hours-per-week |
| COMPAS | 7,214 × 5 | race | is_recid | (none) |
| Dutch | 60,420 × 12 | sex | occupation | edu_level |
| German | 1,000 × 10 | Sex | Risk | Duration, Credit amount |
| Law | 20,798 × 12 | race | pass_bar | lsat, ugpa |

Keep the workshop discretization and the 5-fold splits.

**B2. Several constraints:** for each dataset, add constraints one at a time, up to 5:

1. The main constraint.
2. For the strongest proxy W (largest per-attribute contribution in E1): W ⊥ outcome | admissible, protected.
3. A second protected attribute where available, e.g. race in Adult (requires adding race to the Adult preprocessing).
4. Further proxy constraints, in decreasing proxy strength.

Record the constraint list in the config.

**B3. Data-quality scenarios.** Start from a clean table, choose attributes (A, B, Z) with near-zero CMI(A;B|Z) in the clean data, inject a spurious A–B dependence, then enforce A ⊥ B | Z and measure the distance to the **clean** data. Three injections:

- **Label leakage:** replace A by a copy of B with probability q (q ∈ {0.1, 0.3, 0.5}), otherwise keep it.
- **Default-value imputation:** make A missing with a probability that depends on B, then fill missing A with a fixed default value.
- **Selection bias:** keep each row with a probability that depends jointly on A and B.

Use Adult and Law as clean sources, plus the Car and Boston scenarios in `legacy_experiment_material.zip` (ask Mostafa for that archive).

**B4. Controlled synthetic generator** (`benchmarks/synthetic.py`): a small Bayesian network with tunable strengths, so that every non-private quantity is known exactly.

- Z ~ uniform on k_Z values. X depends on Z, and Y depends on Z (strength 0.3, fixed).
- **Proxies** W_1..W_m: W_i depends on X with strength a, and Y depends on W_i with strength b (a chain X → W → Y).
- **One-sided attributes:** depend only on X, or only on Y.
- **Residual direct dependence** of Y on X given Z, with strength c.
- **Noise attributes:** independent of everything.
- **Strength** is the probability of copying the parent's value instead of drawing uniformly.
- **Knobs:** a, b ∈ {0, 0.2, 0.4, 0.6, 0.8}; c ∈ {0, 0.2}; m ∈ {1, 2, 4}; domain size k ∈ {2, 4}; total attributes d ∈ {6, 10, 20}; N ∈ {1k, 10k, 100k}.

**B5. Scale:** the B4 generator with d ∈ {20, 50, 100} and 1–5 constraints. Optionally, ACS Income from `folktables`.

## 13. Evaluation measures

All measures are computed per run (dataset × method × ε × N × seed × fold).

**Constraint satisfaction:**

- `model_cmi[c]`: exact CMI of each constraint c in the **fitted model**, computed from `model.marginal(X ∪ Y ∪ Z)`. Must be ≤ 1e-8 for all structural methods. For repair baselines there is no single fitted model; skip this measure.
- `table_cmi[c]`: empirical CMI of the synthetic table.
- `cmi_floor[c]`: the expected empirical CMI of a table of the same size sampled from a distribution satisfying the constraint. Use the approximation (|X|−1)(|Y|−1)|Z| / (2n), where |·| is the number of joint values; also estimate it by simulation once per dataset.
- `ci_pvalue[c]`: p-value of the chi-squared / G-test (existing `independence.py`).

**Fidelity:**

- `tvd_k`: average total variation distance between real and synthetic k-way marginals, for k = 1, 2, 3. Use all scopes, or a random sample of 200 when there are more.
- `workload_err`: average TVD over AIM's workload.
- `kl_exact`: KL(P_real ‖ P̂_model), only when the full domain has ≤ 10⁶ cells.
- `tvd_to_opt`: the same as `tvd_k`, but against a large sample (10 × N) of `OptRepair(Real)`, the best achievable distribution that satisfies the constraint.
- `tvd_to_clean`: B3 only, distance to the clean data.

**Downstream (B1, B3):**

- `auc`, `acc`: train logistic regression and XGBoost on the synthetic table and test on the real test fold.
- `dp_gap`, `eo_gap`: demographic-parity and equalized-odds differences of the trained classifier on the real test fold (fairlearn).

**Structure** (saved in the structure JSON; summarized in the CSV):

- Selected edges, scopes or DAG parents.
- `side[w]` for every free attribute: L, R, or isolated.
- `n_rejected`: rejected candidates, per round and in total.
- `jaccard_vs_unconstrained`: overlap of selected edges with the unconstrained run on the same seed.
- `mi_sum`: total mutual information of the selected tree (MST family), compared with ChowLiu and ChowLiu-CI.

**Theory diagnostics** (E1, E2):

- `repair_cost` = CMI(X;Y|Z) of the real data.
- `bestsplit_cost` = min over splits of CMI(L;R|Z).
- `price` = bestsplit_cost − repair_cost, plus a per-attribute breakdown: for each free attribute, the cost increase from moving it to the other side.
- `structural_cost[S]` = KL(P_real ‖ best model with scopes S), computed by fitting Private-PGM to **exact** (noise-free) marginals of S. Compute it for the structure each method selected.
- Noise constant (optional, later): Mostafa will provide the formula and a reference implementation.

**Cost:** wall-clock seconds per phase (select, measure, fit, sample), peak memory, and admission-test time.

---

# Part IV: Experiments

## 14. Experiment list

Each experiment lists the question, the setup, and the outputs. "Seeds" means 10 seeds unless stated. Privacy grid: ε ∈ {0.1, 0.5, 1, 5, 10} (the workshop grid), δ = 1e-9. Data-size grid: subsample the training fold to 10%, 30% and 100%.

**E0. Correctness tests** (pytest; must pass before any other experiment):

1. SepIndex = brute force on 5,000 random scope sequences.
2. DSepIndex = pgmpy on 2,000 random DAGs.
3. For every structural method on every B1 dataset: `model_cmi ≤ 1e-8`. Some unconstrained runs must have `model_cmi > 0` (shows the test is sensitive).
4. The optimal repair on random small distributions satisfies CMI = 0 and KL(P ‖ Q*) = CMI(P) to 1e-9.
5. The ledger sums to ≤ ρ for every method and run.
6. Same seed ⇒ identical output.

**E1. Non-private price analysis** (B1 and B4):

- **Question:** how large is the price of undirected structure, and which attributes cause it?
- **Compute:** repair_cost, bestsplit_cost, price and its per-attribute breakdown; ChowLiu vs ChowLiu-CI MI sums; structural_cost of the selected structures.
- **Outputs:** table per dataset; waterfall bar chart per dataset (repair cost, then the increase per proxy).
- **Intuition to look for:** the price is large exactly when strong proxies exist.

**E2. Controlled crossover** (B4):

- **Question:** when does structural enforcement beat repair after release?
- **Methods:** PrivCI-AIM, AIM+Repair, AIM+Decouple, PrivCI-PrivBayes, PrivBayes+Repair, PrivCIR. Sweep proxy strengths (a, b), ε and N.
- **Outputs:**
  - `tvd_to_opt` and `kl_exact` vs ρ·N² (log x-axis), one line per method;
  - a "winner map" heatmap with proxy strength on one axis and ε (or ρ·N²) on the other, coloured by the best method.
- **Intuition to look for:** structure wins at small ρ·N² and weak proxies; repair or directed structure wins at large ρ·N² and strong proxies.

**E3. Structure vs. repair vs. constrained fitting on real data** (B1):

- **Methods:** {MST, AIM, PrivBayes} × {structural, +Repair, +Decouple}, plus PrivCIR and PreFair-G. Full ε grid and N grid.
- **Outputs:**
  - boxplots by ε (extend `plot_boxplots_by_epsilon.py`);
  - Pareto plots of `table_cmi` vs `tvd_2` and vs `auc` (extend `plot_pareto_fairness_utility.py`);
  - lines vs ρ·N².

**E4. Certification** (B1):

- **Question:** do our methods satisfy the constraint exactly, and what goes wrong with the wrong check?
- **Outputs:**
  - scatter of `model_cmi` (log scale) vs `table_cmi`, with the `cmi_floor` line;
  - violation rates of the wrong-graph ablations;
  - number of extra rejections of the triangulated-graph ablation.

**E5. Several constraints** (B2):

- **Methods:** structural methods vs sequential `+Repair`.
- **Outputs:**
  - utility (`tvd_2`, `auc`) vs number of constraints;
  - the maximum remaining CMI across constraints for repair baselines;
  - admission time.
- **Intuition to look for:** structure keeps all constraints exactly; repair leaves residual violations that grow with the number of constraints.

**E6. End-to-end comparison with prior work** (B1):

- **Methods:** all four integrations vs PreFair-G, PrivCIR, the workshop configuration (PrivCI-MST with equal ρ/3 split), and the unconstrained methods.
- **Outputs:** main results table (mean ± 95% CI), paired one-sided Wilcoxon tests (extend `generate_hypothesis_tables.py`), AUC and fairness gaps.

**E7. Data quality** (B3):

- **Output:** `tvd_to_clean` and downstream AUC on clean test data vs ε, for each injection type and strength.

**E8. Selection quality** (B1, B4):

- **Questions:** how close is private greedy tree selection to the best feasible tree, and does planned side assignment help?
- **Outputs:**
  - histogram of mi_sum(PrivCI-MST) / mi_sum(ChowLiu-CI) across seeds and ε;
  - "where proxies go" bar charts: frequency of each proxy on each side, incremental vs planned.

**E9. Scalability** (B5):

- **Outputs:** runtime and admission overhead vs d and vs number of constraints; number of candidates rejected per round for PrivCI-AIM.

## 15. Plots

Write one script per figure family in `src/privci_j/plots/`. Each script reads only `results/journal/*.csv` and `structures/*.json` and writes PDF and PNG to `results/journal/figures/<family>/`. Save every figure we discuss; we will decide later which go into the paper.

**Structure graphs** (`plot_structures.py`). For one dataset and seed:

- Panels side by side: unconstrained MST vs PrivCI-MST vs PreFair-G vs ChowLiu-CI, and AIM vs PrivCI-AIM (scope graph).
- **Node colour by role:** X red, Y blue, Z green, free attributes grey. A light background shading shows each free attribute's side (L or R).
- **Edge width:** mutual information in the real data. Edges present in the unconstrained structure but removed by the constraint are drawn dashed and light.
- **Layout:** compute it once per dataset, e.g. `networkx.spring_layout` on the ChowLiu tree with a fixed seed, and reuse it in every panel so that panels are comparable.

**Consensus graphs** (`plot_consensus.py`): edge or scope frequency across 10 seeds as edge opacity, at ε ∈ {0.5, 5}.

**DAGs** (`plot_dags.py`): PrivBayes vs PrivCI-PrivBayes vs PrivCI-PrivBayes-moral, with colliders on proxies highlighted. A hierarchical layout (graphviz `dot`, if available) works best.

**Other figure families:**

- **Price waterfall** (`plot_price.py`) for E1.
- **Crossover lines and winner heatmaps** (`plot_crossover.py`) for E2 and E3.
- **Pareto and boxplots:** extend the existing workshop scripts.
- **Certification scatter** (`plot_certification.py`) for E4.
- **Several constraints** (`plot_multi_ci.py`) for E5.
- **Proxy sides and selection quality** (`plot_selection.py`) for E8.
- **Runtime** (`plot_runtime.py`) for E9.

**Style:**

- One colour per method family; solid lines for structural methods, dashed for repair, dotted for constrained fitting.
- Log scale for CMI and for ρ·N².
- Always show 95% confidence intervals across seeds.

---

# Part V: Logistics

## 16. Output format and reproducibility

**Results CSV** (`results/journal/<experiment>.csv`, long format, one row per measurement):

    experiment, benchmark, dataset, constraint_set, method, variant, eps, delta, rho,
    n_frac, n_train, seed, fold, metric, metric_key, value, run_id

`metric_key` holds the constraint name for per-constraint metrics, or k for `tvd_k`.

**Structure JSON** (`results/journal/structures/<run_id>.json`): selected scopes, edges or DAG; side assignment; rejected counts per round; the budget ledger; timings; config hash; git commit.

**Rules:**

- Every run is fully determined by (config, seed, fold). Seed every random generator: numpy, python `random`, jax, and DataSynthesizer.
- Configs live in `config/journal/`. Keep a `fast.yaml` (3 seeds, 2 ε values, 2 datasets) for development.
- Never commit generated data or results; they are already in `.gitignore`. Commit code, configs and small summary tables only.
- Use a run cache: skip a run if its output already exists (as `generate.py` does with `already_done`).
- Work in small pull requests into `journal`, one per milestone. Mostafa reviews them.

## 17. Known issues in the current code

1. **Inconsistent constraints.** Generation uses PROTECTED/OUTCOME/ADMISSIBLE, but evaluation uses INDEPENDENCE, which differs for three datasets:

   | Dataset | Evaluated as |
   |---|---|
   | COMPAS | priors_count ⊥ is_recid \| race |
   | Dutch | economic_status ⊥ cur_eco_activity \| sex, edu_level |
   | German | Job ⊥ Risk \| Sex, Age |

   Fix with the unified specification of Section 8. Do not edit the workshop config; create new journal configs.
2. **Exponential feasibility test.** `privcig.select_edges_mst.violates_fairness` enumerates all simple paths, which takes exponential time. Its meaning is correct (every path must pass through an admissible attribute, i.e. separation by Z), so SepIndex is a drop-in replacement. Verify they agree on small cases.
3. **Unreadable requirements file.** `requirements.txt` is UTF-16 encoded, and pip cannot read it on some systems. Use `requirements-publish.txt`, and add `requirements-journal.txt` (UTF-8) with any new packages (DataSynthesizer, pgmpy, xgboost, pytest).
4. **Model-level CMI is not computed anywhere.** It is needed for E0 and E4 (Section 13).

## 18. Milestones

**Week 1: setup**
- [ ] Set up the environment.
- [ ] Reproduce the workshop pipeline with `config/config.fast.yaml`.
- [ ] Read Part I and the starred papers in Section 19.
- [ ] Write a one-page summary of how MST and AIM work in the vendored code (where selection, measurement and fitting happen).

**Week 2: core components**
- [ ] `constraints.py` and the journal configs.
- [ ] `admission.py` with SepIndex, DSepIndex and tests (E0.1–E0.2).
- [ ] `models.py`: exact model marginals and model-level CMI.
- [ ] `ledger.py`.

**Week 3: MST family and E1**
- [ ] Refactor PrivCI-MST onto the new interface; check it reproduces the workshop numbers (same seeds, ρ/3 split).
- [ ] Non-private references (ChowLiu, ChowLiu-CI, BestSplit) and E1.

**Week 4: AIM and repair**
- [ ] `repair.py` with tests (E0.4).
- [ ] PrivCI-AIM and the wrong-graph ablations.
- [ ] E0.3, E0.5, E0.6.

**Week 5: synthetic benchmark**
- [ ] Synthetic generator (B4).
- [ ] E2 at small scale; share the crossover plot early.

**Week 6: PrivBayes and real data**
- [ ] PrivBayes, PrivCI-PrivBayes, the moral-graph ablation.
- [ ] E3 and E4.

**Week 7: remaining experiments**
- [ ] B2 and B3; E5, E6, E7.

**Week 8: wrap-up**
- [ ] E8, E9; all figure scripts.
- [ ] A results summary page `docs/JOURNAL_RESULTS.md` listing every figure with a 2–3 sentence interpretation.

**Stretch:** PrivMRF integration, ACS Income, planned side assignment (`PrivCI-AIM-planned`).

Post a short update (what was done, what is blocked, one figure) every week.

## 19. Reading list

Starred papers are required before writing code.

- ★ Our workshop paper, *Structure Selection for Fairness-Constrained Differentially Private Data Synthesis* (ICDEW 2026; arXiv:2603.12112).
- ★ McKenna, Miklau, Sheldon. *Winning the NIST Contest: A Scalable and General Approach to Differentially Private Synthetic Data* (MST). JPC 2021.
- ★ McKenna, Mullins, Sheldon, Miklau. *AIM: An Adaptive and Iterative Mechanism for Differentially Private Synthetic Data*. PVLDB 2022.
- ★ McKenna, Sheldon, Miklau. *Graphical-Model Based Estimation and Inference for Differential Privacy* (Private-PGM). ICML 2019.
- Zhang et al. *PrivBayes: Private Data Release via Bayesian Networks*. ACM TODS 2017.
- Pujol et al. *PreFair: Privately Generating Justifiably Fair Synthetic Data*. PVLDB 2023.
- Cai et al. *Data Synthesis via Differentially Private Markov Random Fields* (PrivMRF). PVLDB 2021.
- Dwork and Roth. *The Algorithmic Foundations of Differential Privacy*, Chapters 2–3.
- Koller and Friedman. *Probabilistic Graphical Models*: Section 3.3 (d-separation) and Section 4.3 (separation in Markov networks).

## 20. Glossary

| Term | Meaning |
|---|---|
| Scope | Set of attributes whose marginal is measured; one model factor per scope |
| Scope graph | Attributes as nodes, with an edge if two attributes share a scope |
| Separation | Z separates X and Y if, after deleting Z, no component contains both an X and a Y attribute |
| d-separation | The DAG analogue; colliders (common children) block paths unless they or their descendants are conditioned on |
| Free attribute | An attribute in none of X, Y, Z |
| Proxy | A free attribute related to both X and Y |
| Side | Whether a free attribute ends up with X (L) or with Y (R) after enforcement |
| Admission test | Check that adding a candidate scope keeps all required separations |
| Model-level CMI | CMI of the fitted distribution; 0 for structural methods |
| Optimal repair | P(z)P(x\|z)P(y\|z)P(w\|x,y,z): the smallest-loss change that satisfies one constraint |
| ρ·N² | Privacy budget × squared data size; the combined privacy/data knob in E2 and E3 |
