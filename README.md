# Recovering a Planar Brownian Range from Half-Plane Times

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25506626.svg)](https://doi.org/10.5281/zenodo.25506626)

**Research draft (7 pages, December 2026) — Open for expert mathematical scrutiny**

- **Archived preprint (Zenodo DOI):** [`10.5281/zenodo.25506627`](https://doi.org/10.5281/zenodo.25506627) (all versions: [`10.5281/zenodo.25506626`](https://doi.org/10.5281/zenodo.25506626))
- **Manuscript (PDF):** [`halfplane_reconstruction.pdf`](halfplane_reconstruction.pdf)
- **LaTeX source:** [`halfplane_reconstruction.tex`](halfplane_reconstruction.tex) (requires [`notes.sty`](notes.sty))
- **Independent numerical verification:** [`verify_numerics.py`](verify_numerics.py)

> **Status & Provenance (AI Use Disclosure):** This research draft was developed with AI assistance for proof discovery, exposition, and independent cross-checking (cross-model adversarial audit plus Monte Carlo / pathwise numerical checks of Sections 1–3 and 6). **It has not yet undergone human peer review or formal machine verification.** Feedback, counterexamples, gap reports, missing-literature pointers, and collaboration inquiries are warmly welcome via GitHub Issues.

---

## Summary of Result

Let $B_t = R_t e^{i\Theta_t}$ ($0 \le t \le 1$) be standard planar Brownian motion started at the origin, and for each angle $a \in \mathbb{R}/(2\pi\mathbb{Z})$ let

```math
H(a) = \int_0^1 \mathbf{1}_{\{\Theta_t \in (a,\, a+\pi)\}}\,dt
```

denote the occupation time of the *labelled* open half-plane to the left of the ray of angle $a$.

**Main Theorem:** Almost surely, the countable dyadic family $(H(a) : a/\pi \text{ dyadic in } [0,2))$ Borel-determines:
1. the full planar occupation measure $`\nu = \int_0^1 \delta_{B_t}\,dt`$,
2. the compact range $S = B[0,1]$, and
3. the endpoint $B_1$.

Conversely, there is no Borel map of $\nu$ that recovers the time-parametrized path $B$ almost surely, and unlabelled half-plane times $\{H(a), 1-H(a)\}$ cannot distinguish $B$ from $-B$.

In particular, this gives a candidate **disproof of Conjecture 1.3** of Pemantle, Peres, Pitman, and Yor (*Electron. J. Probab.* 6 (2001), paper 10; `arXiv:math/0404097`), which conjectured that in $d = 2$ the angular occupation measure $`\mu_\Theta`$ on $S^1$ does not determine the range $B[0,1]$ (note that $`H(a) = \mu_\Theta((a, a+\pi))`$ uses strictly less information than $`\mu_\Theta`$, retaining only the antipodal difference $`D_0(a) = L_0(a) - L_0(a+\pi)`$).

---

## Proof Overview

1. **Section 1 — Angular increment formula:** Polar Itô's formula applied to $`r^{2k+2} G_a(\theta)`$ yields continuous angular densities $`L_k`$ of $`R_t^{2k}\,dt`$ whose increments on an arc $I=(a,b]$ of length $h \le 1$ satisfy

   ```math
   L_k(b) - L_k(a) = 2\int_0^1 R_t^{2k+1}\mathbf{1}_I(\Theta_t)\,d\beta_t^\theta + E_k(I), \qquad \|E_k(I)\|_4 \le C_k h.
   ```

2. **Section 2 — Mixed spatial quadratic variation ladder:** Starting from $`D_0 = -H' = L_0(a) - L_0(a+\pi)`$, iterated mixed spatial quadratic variations along dyadic grids recover the alternating antipodal combinations $`D_k(a) = L_k(a) + (-1)^{k+1}L_k(a+\pi)`$ for every $k \ge 0$:

   ```math
   \lim_{n\to\infty}\sum_{I\subset(0,x]} \Delta_I D_0\,\Delta_I D_k = 4\int_0^x D_{k+1}(a)\,da.
   ```

   - *Related precedent:* Kaspi & Rosen (*Séminaire de Probabilités XXXIV*, 2000, pp. 171–184) proved spatial quadratic variation formulas with the same factor $4$ for planar Brownian line local times $L_t^{a,\theta}$, corresponding for $a=0$ to $R_t^{-1}$-weighted angular local times; here we start from unweighted $D_0$ and iterate mixed variations to climb the radial moment ladder $R_t^{2k}$.

3. **Section 3 — Signed-measure moment inversion:** Folding angles to $[0,\pi)$ with sign $`\sigma_t \in \{\pm 1\}`$ encodes $\nu$ into the compactly supported signed measure $`\rho = \int_0^1 \sigma_t \delta_{(a_t,\sigma_t R_t^2)}\,dt`$, whose moments are exactly $`\int q(a)D_k(a)\,da`$. Stone–Weierstrass recovers $\rho$, hence $\nu$ and $`S = \mathrm{supp}(\nu)`$.

4. **Sections 4–5 — Cut-point endpoint recovery & Borel measurability:** Using the Lawler–Schramm–Werner intersection exponent $\zeta_2 = 5/8$ ($\xi(1,1)=5/4$) and Burdzy (1989) cut times, $B_1$ is characterized as the unique nonzero limit of distinct topological cut points of $S$ that is not itself a cut point (closing a citation gap in PPPY Section 5's use of Burdzy–Lawler 1990 Theorem 1.4). Polish-space regular conditional distributions convert pathwise uniqueness into Borel maps.

5. **Section 6 — Loop-reversal obstruction:** Mixing planar Brownian bridges over $D = [1/8, 1/4] \times [3/4, 7/8]$ yields an $L^2$-density law absolutely continuous with respect to Wiener measure that is invariant under loop reversal, ruling out time-order recovery from $\nu$.

---

## Reproducing the Build & Numerical Checks

### 1. Recompile the PDF
With `tectonic` (or `pdflatex` / `lualatex`):
```bash
tectonic -X compile halfplane_reconstruction.tex
# or:
pdflatex halfplane_reconstruction.tex && pdflatex halfplane_reconstruction.tex
```

### 2. Run Independent Numerical / Monte Carlo Verification
Requires Python 3.9+ and `numpy` (runs in ~20–30 seconds with fixed seed `20261221`):
```bash
python verify_numerics.py
```

The script independently checks:
- **Section 1:** Exact polar Itô formula for $L_0, L_1, L_2$ against empirical angular histograms ($N = 500{,}000$ steps) and $D_0 = -H'$.
- **Section 2:** Mixed spatial quadratic variation identity $`\sum \Delta_I D_0\,\Delta_I D_k \to 4\int_0^x D_{k+1}`$ for $k = 0, 1, 2$ (confirming factor `4`, alternating signs $(-1)^{k+2}$, $O(\sqrt{h})$ $L^2$ convergence rate across dyadic levels $n = 4,\dots,9$, and pure end-to-end recovery from empirical $H(a)$ alone with $N = 10^6$ steps).
- **Section 3:** Pointwise inversion $(a, y) \mapsto \mathrm{sgn}(y)\sqrt{|y|}e^{ia}$ and signed-measure moment identity across $k = 0, 1, 2, 3$.
- **Section 6:** Exact Gaussian kernel product formula and upper bound across $400{,}000$ Monte Carlo draws per test pair.

---

## Priority Screen Note

A literature screen through 21 December 2026 (including forward citations of PPPY 2001 in OpenAlex and Semantic Scholar, and searches on spatial quadratic variation of planar angular/line local times) found no prior proof or disproof of Conjecture 1.3. This is a limited negative search result and does not certify priority; pointers to any earlier work are very welcome.

---

## License

- **Manuscript, LaTeX source, PDF, and documentation** (`halfplane_reconstruction.tex`, `halfplane_reconstruction.pdf`, `notes.sty`, `README.md`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Verification script** (`verify_numerics.py`): MIT License

See [`LICENSE`](LICENSE) for full terms.
