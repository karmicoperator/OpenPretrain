# When can a learner improve its own learning exponentially?

**A finite, conditional theorem for arbitrary learning procedures**  
HIVEMIND · 17 December 2026 · Home PC studies 50, 51 and 53

The strongest result is a way to certify accelerating **gains in how well a fresh student learns**. The proof accepts any finite collection of learning procedures. It requires an initial advantage that transfers to future outcomes and enough movement of probability in useful directions. It permits a fallible practice signal. It gives an exact worst case, including a counterexample whenever the conditions fail.

In the search study, the first gain from each of 18 independent starts and their later selection probabilities suffice to guarantee acceleration of the aggregate through round **10**. The measured expected utility accelerated through round **15**. In a separate test that let the system rewrite more of its machinery, the self-editing writer underperformed a fixed writer with the same memory on unfamiliar tasks. There is no demonstration of exponential growth of the whole system.

## 1. What is being measured?

At each checkpoint erase the student's solution, give it a fresh task and the same budget, and measure its utility on a separate check. Let \(J_t\in[0,1]\) be expected utility using the learning procedure after \(t\) revisions. Charge the cost of producing that procedure separately. The test for a finite exponential interval is

\[
G_t=J_t-J_{t-1},\qquad G_1>0,\qquad G_t\ge \rho G_{t-1}\quad(2\le t\le T),\quad \rho>1 .
\]

By induction and summation,

\[
G_t\ge G_1\rho^{t-1},\qquad
J_t-J_0\ge G_1\frac{\rho^t-1}{\rho-1}.
\]

This is a lower bound on cumulative lift above the start. The raw score need never multiply by \(\rho\). A bounded score forces \(T\le\log_\rho(1+(\rho-1)(1-J_0)/G_1)\). A very small first gain leaves room for a long interval. A faster learner may reach the ceiling in fewer rounds.

## 2. A sharp general theorem

Fix a finite set of contexts and possible learning procedures. A coordinate \(i\) may identify a task together with an entire learning algorithm, including how it chooses future updates. Include needed randomness and history in the context. Write \(p_{t,i}\) for their joint probabilities. They sum to one at every checkpoint. Let \(q_i\in[0,1]\) be the conditional mean future utility of that choice. Require a **common payoff vector** across checkpoints. A changed procedure must have its own coordinate. Keep the task distribution, information available, evaluator and student budget fixed.

Then \(J_t=p_t\cdot q\). Define the initial movement \(h=p_1-p_0\) and the acceleration contrast

\[
d_t=(p_t-p_{t-1})-\rho(p_{t-1}-p_{t-2}).
\]

Suppose we know only that \(h\cdot q\ge a>0\). Assume this is feasible, so \(a\le\sum_{h_i>0}h_i\). Define

\[
B_t(a)=\max_{\lambda\ge0}
\left[\lambda a-\tfrac12\lVert d_t-\lambda h\rVert_1\right].
\]

**Theorem.** The inequality \(G_t\ge\rho G_{t-1}\) holds for **every** bounded payoff vector consistent with that first-gain bound if and only if \(B_t(a)\ge0\). The entire interval is certified exactly when this holds at every \(t=2,\ldots,T\). This statement concerns the fixed sequence of policies under comparison. A change to payoffs that would also change the training feedback or the policy sequence requires a new analysis.

**Proof.** For any \(\lambda\ge0\),

\[
G_t-\rho G_{t-1}=d_t\cdot q
\ge\lambda a+\sum_i\min(0,d_{t,i}-\lambda h_i).
\]

The residual vector sums to zero, so its negative entries sum to minus half its absolute mass. This proves the bound.

To see sharpness, let \(q_i=1\) where \(d_{t,i}-\lambda h_i<0\), and zero where it is positive. At equality either value or any fraction is allowed. As \(\lambda\) increases, the attainable \(h\cdot q\) moves upward. At each nonzero-\(h_i\) breakpoint \(d_{t,i}/h_i\) it gains an interval of width \(|h_i|\). If a minimizer at zero already meets the lower bound, take it. Otherwise, advance to the first nonnegative breakpoint where \(a\) becomes reachable. Feasibility guarantees one. Set enough tied coordinates fractionally to make \(h\cdot q=a\). Both inequalities are equalities for this choice. The resulting payoff attains the bound. In particular a negative bound supplies a counterexample, even though the actual payoff could still perform well. ∎

**Multiple starts.** Partition coordinates by founder with constant sampling weights \(w_j\). Normalize each group to mass one. Given separate initial bounds \(a_j\), the sharp aggregate bound is \(\sum_j w_j B_{t,j}(a_j)\), since the admissible payoff sets factor. A guarantee for the mean does not require every founder to improve at every step.

**What information is indispensable?** If practice feedback can be identical in two worlds with held-back utility \(q\) and \(1-q\), then the same policy change has opposite gains. No architecture can guarantee strict improvement across both. Even one positive first gain is insufficient if later movement shifts to unrelated decisions. The formula quantifies how much that movement can cost.

## 3. A constructive sufficient condition for self-composition

The theorem above checks any given sequence. Here is a mechanism with a predictable early interval. For each context assign a positive public loss \(L_i\) to each candidate, and set \(s_i=-\log L_i\). A learner gives candidates weights \(g_b(L)=L^{-b}\) relative to a fixed prior \(\pi\). If it proposes and accepts the composite \(g_b(L)g_b(L)\), the compiled successor has exponent \(2b\) at unchanged storage and one weight evaluation per candidate. Put

\[
p_b(i\mid x)=\frac{\pi_i(x)\exp(b s_i(x))}{\sum_j\pi_j(x)\exp(b s_j(x))},\qquad F(b)=\mathbb E_x\mathbb E_{p_b}[q_i(x)].
\]

Suppose the public scores within each context have range at most \(R\), and \(C=\mathbb E_x\operatorname{Cov}_{p_{b_0}}(q,s)>0\). This is a transfer assumption. It allows some public rankings to be wrong. Take \(b_0>0\). If the learner accepts successive doublings through \(b_T=2^T b_0\), put \(D=R^2(b_T-b_0)/4\). For \(D<C\),

\[
\frac{G_t}{G_{t-1}}\ge 2\frac{C-D}{C+D}\quad(2\le t\le T).
\]

In particular \(D\le C(2-\rho)/(2+\rho)\) suffices for any \(1<\rho<2\). This bound can be conservative.

**Proof.** Within one context, differentiating the normalized weights gives \(p'_i=p_i(s_i-\bar s)\). Thus \(F'(b_0)=C\). Differentiating again gives

\[
F''(b)=\mathbb E_x\mathbb E_{p_b}[(q-\bar q)(s-\bar s)^2].
\]

Its absolute value is bounded by the expected within-context variance of \(s\), at most \(R^2/4\) by comparing to the midpoint of the score interval. Hence \(C-D\le F'\le C+D\) throughout. Integrate on adjacent exponent intervals. Each successive interval has twice the preceding length. ∎

This result applies to arbitrary underlying tasks with that feedback interface. It explains why self-composing the probability rule can accelerate expected improvement early. It gives no advantage over a good fixed policy by itself. Rejected revisions, quantized tickets and varying trajectories are handled directly by Section 2.

## 4. A dimension-independent bound for learning an update rule

This second result covers a family where the utility has extra structure. Consider a linear response with positive squared singular values \(\lambda_i\). Write \(r_i=\lambda_i/\lambda_{\max}\) and let \(w_i\ge0\) be fractions of initial squared error in the corresponding parameter directions. For a fresh target the weights may be arbitrary and sum to one. Use the normalized gain \(r_i^{\beta_t}/\lambda_{\max}\) on the adjoint response in the observed axes. The step removes the fraction \(r_i^{u_t}\) of the parameter error component, with \(u_t=1+\beta_t\). Assume \(u_t\) decreases strictly and stays nonnegative on the interval.

The score in exact arithmetic is

\[
J_t=1-\sum_i w_i(1-r_i^{u_t})^2 .
\]

If any positive weight lies at \(0<r_i<1\), then for each pair of consecutive updates

\[
\frac{G_t}{G_{t-1}}\ \ge\
\frac{u_{t-1}^2-u_t^2}{u_{t-2}^2-u_{t-1}^2}.
\]

**Proof.** Set \(c=-\log r_i>0\) and \(E(u)=(1-\exp(-cu))^2\). The derivative with respect to \(u^2\) is

\[
\frac{E'(u)}{2u}=c^2 e^{-cu}\frac{1-e^{-cu}}{cu}.
\]

Both factors varying with \(u\) decrease, since \((1-e^{-z})/z=\int_0^1 e^{-az}\,da\). The limit at \(u=0\) is \(c^2\). The drop in error per unit drop in \(u^2\) therefore increases as \(u\) decreases. Integrate over the two adjacent intervals, multiply by \(w_i\) and sum. A strongest direction with \(r_i=1\) contributes zero to both gains. If every active component is already solved, both gains vanish. As \(r_i\) tends to one from below the bound becomes tight. ∎

This covers any dimension, spectrum and target direction satisfying the model. For isotropic targets the weights average to \(1/d\). The measured systems use a classical factorization to supply the axes except for diagonal cases. The learned part is the gain law. The proof assumes that exact decomposition. Finite precision maps were checked separately.

## 5. What the sealed runs establish

### Search over arbitrary program choices

Study 51 used 18 starts, six task generators and 32 fresh jobs per generator per start. Each deployed student spent 14 scoring calls. Eight initial alternatives led to eight possible continuations. The auditor spent 65 calls per job to score every branch, plus four 14-call live checks. The procedure could only use the two practice panels. The third panel supplied \(q_i\) after selection. Policy revision cost 1,560 calls per round, 56,160 per teacher across 36 rounds, in addition to initialization. Each of the 18 primary search teachers accepted 19 self-products, with some rejections between them.

The finite test is conditional on the 3,456 jobs and their drafts, edits and checks. Each row of eight branches has total probability \(1/3456\). The integer allocation has \(2^{48}\) tickets per job. Recovering that allocation from the sealed inputs on the original machine gives an exact expected score over selection randomness. The archived grades are binary64 means treated as rational values. The following lower-bound analysis was developed after the run.

| Evidence available to the calculation | Last consecutive gain meeting the 1.05 test |
|---|---:|
| One pooled first-gain lower bound and all probability movements | 1 |
| One first-gain bound per start and all probability movements | 10 |
| Actual expected scores over the recorded branches | 15 |
| One realized ticket per job | 0 |

The first two rows use only the indicated lower bounds on utility improvement at round one. They also use the later *policies*, so these are conditional certificates for the observed updates. They do not forecast which edits will be accepted. The initial bounds were calculated from the held-back branch outcomes for this audit. They are not assumptions established for future populations. The pooled bound misses at round 2 by \(3.91\times10^{-8}\). With separate starts, the worst margin is positive through 10 and becomes −0.00045037 at 11. A negative margin means some compatible payoff could fail. The measured payoff continued to improve.

Mean expected utility was **0.67296856** initially, 0.67926356 at 12, 0.71032517 at 15, and 0.73130339 at 36. The first lift was only 0.000001573. Each gain through 15 was at least **1.18407×** its predecessor. At 16 the ratio fell to **0.82080×**. The live first step tied. A fixed greedy procedure obtained 0.731700 utility. Both it and the final self-edited rule beat blank in 2,653 of 3,456 live jobs, with 59 wins and 59 losses against each other on this binary indicator, two-sided exact McNemar \(p=1\). The long acceleration interval did not translate into a win over greedy selection.

### Numerical learner

Study 50 produced 18 independently discovered gain trajectories. They first doubled the fitted exponent 13 times, then used a different composition five times, reaching \(\beta=-1\). Later proposals stopped changing the rule. Section 4 gives a ratio of at least **1.61278** through 12 and **1.03962** through 13 for those trajectories. Even the ideal result cannot support a uniform 1.05 claim at 13.

For each stored response \(A\) and learned map \(P\), the checker calculated the isotropic mean \(1-\|I-PA\|_F^2/d\) exactly on the binary64 entries. All 108 systems passed the 1.05 criterion through 12, with minimum ratio 1.61736 or higher. At 13, 90 passed and the 18 near-flat systems missed. With a threshold of 1.03 all 108 passed through 13. In a separate sample, 30,616 of 103,680 reset targets had at least 90% squared-error reduction at 12, 51,799 at 13, and all at 14. A stronger least-squares initialization reached all targets by 8. The longer acceleration interval is partly explained by a weaker start.

### The harder test of recursive improvement

Study 53 allowed the procedure to rewrite its own search decisions while maintaining fixed-size association statistics. Its teacher record was 17,450 bytes. The comparison writer stayed fixed but could still use memory to improve the student procedure. Each trained arm paid 4,860 scored calls per revision, 48 revisions per start, 36 starts. Each fresh student was limited to 14 public calls. Cases include fresh draws from earlier generators and hidden nonlinear objectives generated after training froze. No task-specific rule was added for the hidden objectives.

| Held-back jobs | Initial greedy | Fixed writer with memory | Self-editing writer with memory |
|---|---:|---:|---:|
| Earlier generators, 3,456 | 0.732614 | **0.740225** | 0.738150 |
| Unfamiliar functions, 1,728 | 0.452013 | **0.454781** | 0.453636 |

On the unfamiliar functions the paired mean difference against the fixed writer was **−0.1145 percentage points**. The 95% paired percentile bootstrap interval was −0.2096 to −0.0293 points across starts. Utility fell at round 3 and the second gain already missed the required multiplier. On the earlier generators the first revision lost utility. Thus neither series showed the requested exponential growth from the start. The learned association solver agreed with a direct solve on all 3,456 candidate choices across both memory arms.

On the binary test of beating blank, the self-editing learner reached 1,566/1,728 against 1,550 for the fixed writer, +73 and −57 with exact McNemar \(p=0.1881\). On earlier generators it reached 2,684/3,456 against 2,722, +208 and −246 with \(p=0.08236\). Binary success and mean utility answer different questions. Clustered bootstrap intervals address variation across founders. The paired binary tests are descriptive, with shared founders and multiple comparisons.

**Conclusion.** A learner can compound finite gains when improvements to its update rule keep transferring. A learner can also acquire useful skills while rewriting its own procedure makes it worse than a fixed teacher. The general theorem distinguishes those situations. The experiments leave exponential improvement of the entire machinery unproved.

## 6. Reproduction

The accompanying folder contains the original study plans, sealed record archives, effect sizes and checkers. Run from that folder with Python 3.12. The spectral check needs NumPy. No SSH, project checkout, checkpoint or network is needed for these checks.

```sh
python3 rsi_check_bound.py
python3 rsi_gain_bound.py
python3 verify-workshop.py
python3 verify-spectral.py --workers 4
python3 verify-transfer.py
```

The first checker compares the sharp formula with independent vertex enumeration in 1,800 small cases. The second certifies each margin by matching a feasible worst payoff to the dual bound in exact fractions. See `certificate.csv` for the full margins and `certificate.json` for first gains and hashes. The remaining scripts verify study records and recompute the summary tables.

The integer policy table was recovered after the experiment from the recorded public losses, frozen slopes and specified rounding rule on the home PC. All 3,456 live final selections agree. Local math libraries differed by at most one ticket in a reconstructed weight. The full certificate uses the pinned PC table. The auxiliary workshop report rounds displayed minimum ratios to nine decimals. Four regenerated numerical target panels differed in last-bit normalization on the Mac. Their original PC values were recovered and verified against the sealed hashes, with a local tolerance below \(10^{-14}\) before substitution. All target masks were checked.

These checks establish consistency of the records and arithmetic. They do not independently rerun the original environments or establish secrecy by hash alone. The home PC's original JEPA checkpoint SHA-256 remained `8e0e2a49f6cd21f6f951787ad97b6855797c5b36508730f47cccf7ee04e0be1f`. No official benchmark submission or model promotion was made.
