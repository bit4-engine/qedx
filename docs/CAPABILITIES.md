# `qedx` Saf Yetenek Matrisi (Pure Capabilities Reference)

> **Tek cümle:** `qedx`, sıfır-kayan-nokta-hatalı cebirsel/bilimsel hesaplamayı, bağımsız kanıt denetimini, mikrosaniyelik RLVR/PRM doğrulamasını, 5-oracle adversarial denetimini ve ajan-bağımsız bilimsel keşif dünyalarını (`discovery_episode.v1`) tek bir `#![no_std]` Rust çekirdeğinde birleştiren ve `480.3 KiB` (`491.82 kB`) gzipped WebAssembly içinde sunucusuz çalışabilen STEM motorudur.

---

## 1. Özet Kimlik Kartı

| Özellik | Değer | Açıklama |
| :--- | :--- | :--- |
| **Workspace Yapısı** | **11 crate** (`7` `#![no_std]`, `9` `unsafe = "forbid"`) | `core`, `tcb`, `units`, `chem`, `phys`, `parse`, `verify` tamamen `#![no_std] + alloc`; yalnızca `wasm` ve `py` FFI sınırında `unsafe` izinli |
| **TIR Araç Fiilleri** | **134 fiil** (`60` çekirdek + `74` uzman/PhD/TCB) | `<c>...</c>` → `<r>...</r>` formatında deterministik, yakıt-bütçeli (`Budget`) tek çağrılık araç komutları |
| **İzole TCB Sertifikaları** | **11 sertifika türü** (`qedx-tcb`) | Sıfır dış bağımlılık; `qedx-core` ile hiçbir AST/rasyonel/sadeleştirme kodu paylaşmayan LCF-tarzı doğrulayıcı |
| **Aktif Müfredat Aileleri** | **76 aile** (`L0..L6`) | Temel aritmetikten lisansüstü/PhD araştırma konularına kadar deterministik `(seed, shard_id)` üretici |
| **WebAssembly Boyutu** | **`1,499.41 kB` ham / `491.82 kB` gzip (`480.3 KiB`)** | Matematik + 7B SI Birimler + Fizik + Kimya + `WideBall` + `MolGraph` + GR/QFT + TCB tek pakette |
| **Doğrulama Hızı** | **~4.8 – 15.5 µs (p50)** | Apple M2 Max release C-ABI ölçümü (SymPy 1.14.0'a göre ~106×–329× hız farkı) |
| **Sentetik Üretim Hızı** | **65k – 85k örnek/sn** | 12 çekirdek Rayon (`pure_cot`: 85,455/sn, `tir`: 65,761/sn) |
| **Formal Köprü** | **Canlı Lean 4 `v4.37.1`** | `import` beyaz listeli, `maxHeartbeats` ve POSIX `setrlimit` korumalı sandbox (`lean_bridge.py`) |
| **Doğrulama Durumu** | **176/176 Rust testi · 608/608 RLVR tarama · 134/134 TIR multi-oracle** | `clippy -D warnings`: 0 uyarı; `76×2×4` `RLVRCurriculumLoop`: 0 oracle hatası; `FA=0`, `FR=0`, `6/6` canary Mutation Score |

---

## 2. Ana Yetenek Matrisi

| Katman / Alan | Somut Yetenekler | Örnek TIR Fiilleri / API | Kesinlik Garantisi | Seviye |
| :--- | :--- | :--- | :--- | :---: |
| **1. Temel Aritmetik & Sayı Teorisi** | SVO `BigInt`/`BigRational` (`0.1 + 0.2 = 3/10`), hash-consed Arena AST, `Budget` yakıt sınırı; dışarı-ULP yuvarlamalı `Ball64` aralık aritmetiği + **24-bayt `#![no_std]` `WideBall { mid, rad, exp2 }`**, Herbie-stili sembolik ön-geçiş, Sterbenz tam sıfır (`lo() == 0.0`) ve tam IEEE-754 binary64 `exp_f64`/`sqrt_f64`; GCD/LCM, `mod_pow`/`mod_inv`, Miller–Rabin & Pollard-rho asal çarpanlama, Çin Kalan Teoremi (CRT), lineer Diophantine | `eval`, `gcd`, `mod`, `crt`, `is_prime`, `factor_int`, `eval_ball`, `factorial`, `sum`, `prod` | `ExactInt` / `ExactRat` (tam) · `Ball64`/`WideBall` (100-basamak `mpmath` kuşatmalı) | `L0–L3` |
| **2. Cebir, Polinomlar & Lineer Cebir** | 1–4. derece denklem/eşitsizlik çözümü (karmaşık kökler dahil), $\mathbb{Q}[x]$ üzerinde çarpanlara ayırma, kısmi kesirler, 2×2 lineer/lineer-olmayan sistemler; tam rasyonel RREF/nullspace/determinant/ters, 1×1–3×3 özdeğer & Jordan Normal Formu (JNF); sayısal LU/QR/SVD/en-küçük-kareler/FFT; çok değişkenli indirgenmiş monik Gröbner tabanı & ideal üyelik sertifikası; $\mathbb{F}_p[x]$ & Sylow sayıları | `solve`, `solve_complex`, `sys2`, `factor`, `expand`, `partial_fractions`, `rref`, `det`, `inv`, `eig`, `jordan`, `lu`, `qr`, `svd`, `lstsq`, `fft`, `groebner`, `sylow` | `ExactRat` (RREF, Gröbner, JNF, $\mathbb{F}_p$) · `f64` (LU/QR/SVD/FFT) | `L1–L6` |
| **3. Kalkülüs, ODE, PDE & Dönüşümler** | Sembolik türev/kısmi türev, temel/u-yerine-koyma/kısmi integrasyon, belirli integral + **ortak cebirsel & 32-alt-aralık kutup koruması** (`check_integrand_poles_on_interval`), L'Hôpital limitleri, Taylor serileri, asimptotik & seri yakınsama testleri; `grad`/`hessian`/`critical2d`/`curl`/`laplacian`, 2B Lagrange çarpanları, Sylvester Hessian sınıflandırması; 1. ve 2. derece sabit katsayılı ODE + sayısal Simpson/kök/RK4; Laplace / ters Laplace, 2×2 matris üsteli `expm2`; 1B Isı/Dalga & 2B Laplace PDE modları; Cauchy rezidü & kontur integralleri | `diff`, `integrate`, `limit`, `taylor`, `grad`, `hessian`, `critical2d`, `curl`, `laplacian`, `lagrange2d`, `ode`, `ode2`, `nintegrate`, `nroots`, `laplace`, `inv_laplace`, `expm2`, `pde_mode`, `residue`, `contour_int`, `asymptotic`, `series_test` | Sembolik AST + `ExactRat` · Kutup korumalı aralık kontrolü · `f64` (Simpson/RK4) | `L2–L6` |
| **4. Geometri, Olasılık, İstatistik & Ayrık Matematik** | Üçgen alanı, nokta-doğru & nokta-düzlem uzaklık², kosinüs teoremi, konik dışmerkezlik²; Bayes sonsalı, 2×2 Markov kararlı durum, binom/geometrik/hipergeometrik PMF, normal PDF/CDF/`erf`, lineer regresyon, özet istatistikler; Gram-Schmidt, doğrusal yineleme, kombinatorik (`comb`/`perm`/`catalan`), DoS-sınırlı Dijkstra en kısa yol (`MAX_GRAPH_NODES=4096`) & Kruskal MST (`MAX_GRAPH_EDGES=65_536`) | `triangle_area`, `point_line_dist2`, `point_plane_dist2`, `law_cosines_c2`, `conic_e2`, `bayes`, `markov2`, `binom_pmf`, `geom_pmf`, `normal_cdf`, `erf`, `stats`, `linreg`, `gram_schmidt2`, `recurrence_nth`, `comb`, `perm`, `catalan` | `ExactRat` (geometri, Bayes, Markov, kombinatorik, graflar) · `f64` (CDF/`erf`/regresyon) | `L2–L5` |
| **5. Diferansiyel Geometri, GR, Lie Cebiri & Analiz/Topoloji** | Diyagonal ve **genel simetrik 2B–4B (off-diagonal dahil)** metrikler (`GeneralMetric`), sıfır-atlamalı sembolik ters metrik, tam Christoffel sembolleri, Ricci tensörü, Ricci skaleri (küre `2/C`, hiperbolik `sinh²` → `-2/C` sadeleştirmesi) ve Einstein tensörü $G_{\mu\nu}$; yerleşik `su(2)`/`so(3)`/`sl(2,R)` + `su(2)` Casimir + **8B Gell-Mann `su(3)`** + Jacobi-doğrulamalı keyfi `CustomLieAlgebra` (`dim <= 8`); Hilbert $L^2[a,b]$ iç çarpım & ortogonal projeksiyon; 1B Itô SDE lemması; $d_k d_{k+1}=0$ kontrollü simplisyal homoloji Betti sayısı $\beta_k$ | `ricci_2d`, `ricci_metric`, `einstein_metric`, `lie_bracket`, `lie_su3_bracket`, `su2_casimir`, `l2_inner`, `ito_sde`, `betti_check` | Sembolik AST + `ExactRat` (Lie, Casimir, Betti) · `check_integrand_poles_on_interval` ($L^2$) | `L6` |
| **6. Fizik & 7B SI Birim Cebiri** | 7 bileşenli SI boyut vektörü `DimVec([i8; 7])` (`[M, L, T, I, Θ, N, J]`), afin sıcaklık dönüşümleri (`°C ↔ K ↔ °F`), CODATA sabitleri, çok yollu `FormulaGraph` & fiziksel alan budama; mekanik/termo/optik/akışkan/EM/2-döngü Kirchhoff/Kepler/nükleer yarı ömür/çift yarık/dönme ataleti; sembolik RC/RLC/SHO ODE'leri; Euler–Lagrange, Legendre Hamiltoniyeni, Poisson parantezi, Pauli komütatörleri, Minkowski iç çarpımı & Lorentz dönüşümü; 1B Ising transfer matrisi özdeğerleri (`Ball64`), Schwarzschild kırmızıya kayma²; **momentum-slashed `Tr(\not{p}_1\not{p}_2\not{p}_3\not{p}_4)`, $\gamma^5$ (`-4i\epsilon^{\mu\nu\rho\sigma}`), 6-indeksli 15-terimli Dirac izi ve çok-modlu bozonik Wick VEV / normal sıralama** | `convert`, `dimcheck`, `phys`, `resistors`, `kirchhoff2`, `inertia`, `rolling_v2`, `faraday_emf`, `double_slit`, `kepler_t2_ratio`, `half_life`, `bohr`, `relativity`, `lorentz`, `rotation`, `photoelectric`, `euler_lagrange`, `hamiltonian`, `poisson`, `commutator`, `minkowski`, `partition_z`, `schwarzschild_z2`, `dirac_tr4`, `dirac_slash4`, `dirac_g5`, `fock_ladder`, `wick_boson` | `ExactRat` (birimler, devreler, Dirac, Wick, Minkowski) · `Ball64` (Ising) · `f64` (transandantal) | `L0–L6` |
| **7. Kimya & `#![no_std]` `MolGraph`** | 118 element periyodik tablo, hidrat/iyon ayrıştırıcı, RREF reaksiyon ve asidik/bazik redoks denkleştirme (bağımsız atom/yük korunum kontrolü), sınırlayıcı bileşen stokiyometrisi; güçlü/zayıf asit & diprotik pH, tampon, $K_{sp}$, 4-türlü ICE dengesi; Hess Yasası, Gibbs $\Delta G$, Nernst, Arrhenius, Clausius–Clapeyron, Faraday elektroliz, 0/1/2. derece kinetik; VSEPR, SN1/SN2/E1/E2 mekanizma, koligatif $\Delta T$, standart hücre EMF, oktahedral CFSE; Hückel MO, 6 nokta grubu GOT indirgeme ($C_{2v}, C_{3v}, D_{2h}, D_{3h}, T_d, O_h$), Eyring (`Ball64`); 2-orbital seküler enerji, Woodward–Hoffmann perisiklik, katalitik döngü adımları, **genişletilmiş 18e⁻ organometalik ($\eta^3$-allyl, $\eta^5$-Cp, $\eta^6$-arene, M–M bağları)**; **gerçek `#![no_std]` `MolGraph` bağ-grafı SMILES reaksiyonları** (`H2_Pd`, Markovnikov/anti-Markovnikov `HBr`/`H2O_H+`/`BH3_H2O2`, `PCC`, `KMnO4`, `NaBH4`, para/meta benzen EAS), **RDKit-hizalı `check_atom_valence` valans koruması** (`PF6-`, `ClO4-` gibi geçerli iyonları kabul; `C(C)5`, `C=O=C`, `CFC`, `CClC` gibi hatalı valansları red) ve **küre-küre CIP `R/S` & `E/Z` stereokimya** | `balance`, `balance_chem`, `ph_weak`, `gibbs`, `faraday`, `smiles`, `vsepr`, `mech_classify`, `colligative_dt`, `cell_emf`, `cfse_oct`, `huckel`, `point_group`, `eyring`, `ve_count`, `ve_count_ext`, `cat_step`, `wh_electro`, `wh_cyclo`, `secular2`, `smiles_react`, `cip_stereo` | `ExactRat` (redoks, stokiyometri, mol kütlesi, CFSE, GOT, seküler) · `MolGraph` (bağ grafı/valans/CIP) · `Ball64` (Eyring) · `f64` (pH/Arrhenius) | `L1–L6` |
| **8. Kanıt Çekirdeği (`qedx-tcb`) & Lean 4** | Sıfır bağımlılıklı, `qedx-core`'dan fiziksel olarak izole 11 LCF sertifika denetçisi (sürekli `EquationalChain` / `DerivationChain`, DoS boyut kapaklı: `ChainComplexExactness <= 128`, `LieJacobiCheck <= 16`); çekirdek içi adım-adım `ProofKernel` (yalnızca `Equiv` fail-closed) denetçisi; **canlı Lean 4 `v4.37.1` RLVR köprüsü** (iç içe yorum/string lexer'ı, `sorry`/`admit`/`axiom`/`native_decide`/`attribute`/`local instance`/`run_cmd`/`initialize` engeli, `import` beyaz listesi, tek teorem başlık eşleşmesi, doğrulayıcı kaynaklı `set_option maxHeartbeats`, POSIX `setrlimit`, opsiyonel `lake env lean`) | `tcb_poly_eq`, `tcb_deriv`, `tcb_antideriv`, `tcb_sos`, `LeanVerifier.verify(...)` | Aksiyomatik izole sertifika (`qedx-tcb`) · Gerçek çekirdek doğrulaması (`Lean 4`) | `L3–L6` |
| **9. RLVR / PRM Anti-Reward-Hacking** | 3 aşamalı eşdeğerlik (`is_equiv`): kutup/tanım kümesi kontrolü → kanonik & sınırlı açılım → işaret duyarlı seed'li + AST sınırlarını saran Schwartz–Zippel; **dar tanım kümesi adaptif probe** (`ln(x-50)`, `sqrt(1-x^2)`); sabit ifadelerde örtük kompleks ana dal (`sqrt(-4) == 2*i`, serbest değişkende `sqrt(x^2) != x` korunur); `StrictDomain` transandantal kutup kontrolü; TIR-native 3-eksenli PRM (`soundness`, `progress`, `bridgeability`), **46 uzman fiilde `STRICT_DOMAIN_VERBS` off-task kilidi** (`OffTask = 0.0`), yanlış finalde `<= 0.02` tavanı; `<= 25` kelime sızdırmasız `diagnose_and_coach` | `equiv`, `qedx.is_equiv`, `qedx.is_equiv_qty`, `qedx.score_prm`, `qedx.diagnose_and_coach` | Default-deny · Strateji-bağımsız `score_proof_chain_tcb` (mod çökmesi yok) | Tüm seviyeler |
| **10. Sentetik Veri Fabrikası & Sınav** | Deterministik `(seed, shard_id)` Rayon geri-üretim (`qedx-gen`), `ProofKernel` kapısından %0 zehirlenme garantisi; `Pure-CoT`, tek-çağrılık temiz `<c>...</c><r>...</r>\n\boxed{...}` TIR, Multi-Path, Backtrack, `WhatIf` ve Socratic diyaloglar (`dup8 < 0.01`); `families=[...]` hedefleme, `mine_hard_examples`, `generate_drill`; sıfır kirlenmeli **`exam_v2` ölçüm kiti** (`oracle = 1.0 / 1.0 / 1.0`); `build_hybrid_research_corpus.py` (`qedx` + `lean4`) | `qedx.generate_samples`, `qedx.mine_hard_examples`, `qedx.generate_drill`, `qedx-cli gen`, `build_hybrid_research_corpus.py` | `0` oracle hatası (`76×2×4` sweep) · `0` sınav kirlenmesi · `0.0` Socratic sızıntısı | `L0–L6` |
| **11. Çalışma Ortamları & Arayüzler** | Tarayıcıda tam istemci-taraflı **`qedx-wasm`** sandbox + Astro/React/KaTeX akademik site + **Studio** (2B parametrik Desmos tarzı grafik çizici, çok hücreli TIR defteri, rasyonel matris & RK4 laboratuvarı); Python C-ABI/`ctypes` paketi & kapalı devre **`RLVRCurriculumLoop`**; üst-seviye noktalı virgül duyarlı `qedx-cli` (eval, integrate, prove, balance, tir, gen, didactic) | `WasmTirSession`, `qedx.rlvr.RLVRCurriculumLoop`, `qedx-cli tir` | 100% yerel / deterministik · Sıfır sunucu bağımlılığı (WASM) | — |

---

## 3. `qedx-tcb` İzole Sertifika Envanteri (11 Sertifika)

`crates/tcb` hiçbir dış crate'e ve `qedx-core`'a bağlı değildir; aşağıdaki sertifikaları bağımsız AST ve rasyonel aritmetiğiyle doğrular:

| Sertifika | Doğruladığı İddia |
| :--- | :--- |
| `PolyIdentity` | İki polinom ifadesinin $\mathbb{Q}[x_1,\dots,x_k]$ halkasında özdeşliği |
| `SosNonNeg` | Polinomun $\sum_i w_i q_i^2$ ($w_i \ge 0$) kareler toplamı olarak negatif olmaması |
| `DerivativeCheck` | Verilen ifadenin sembolik türev tanımına göre iddia edilen türevle eşleşmesi |
| `AntiderivativeCheck` | İddia edilen ters türevin türevinin integranda eşit olması |
| `IdealMembership` | Cofactor tanıklarıyla $p = \sum_i h_i g_i$ ideal üyeliği |
| `LinearSystemWitness` | $A x = b$ çözüm vektörünün doğrudan matris-vektör çarpımıyla doğrulanması |
| `EigenpairWitness` | $A v = \lambda v$ özdeğer-özvektör çiftinin doğrulanması |
| `EquationalChain` | Sürekli eşitlik zinciri ($t_0 = t_1 = \dots = t_n$; yalnızca `Refl` ve `PolyRingEq`) |
| `DerivationChain` | Sürekli tanıklı dönüşüm zinciri (`Refl`, `PolyRingEq`, `DiffEq`, `AddSame`, `MulNonZero`) |
| `ChainComplexExactness` | Tam kesinlik kontrolü: $d_k d_{k+1} = 0$ ve $\operatorname{im}(d_{k+1}) = \ker(d_k)$ ($\operatorname{rank}(d_k) + \operatorname{rank}(d_{k+1}) = \operatorname{cols}(d_k)$, $H_k = 0$; DoS sınırı: boyut `<= 128`) |
| `LieJacobiCheck` | Yapı sabitlerinin antisimetrisi ve tam Jacobi özdeşliği (DoS sınırı: `n <= 16`) |

---

## 4. 76 Aktif Ailenin Müfredat Dağılımı (`L0..L6`)

| Seviye / Grup | Aile Sayısı | Aileler |
| :--- | :---: | :--- |
| **Temel Aritmetik & Birimler (`L0–L1`)** | 8 | `equiv_frac_decimal`, `prime_cancel_ratio`, `distributive_mental`, `exact_frac_chain`, `phys_units_dense`, `radical_exponent_norm`, `algebraic_equiv_judge`, `stepgraph_simplify` |
| **Cebir, Kombinatorik & Temel STEM (`L2`)** | 11 | `poly_expand_factor`, `factor_cancel_rational`, `linear_quadratic_cubic`, `inequality_interval`, `v07_rational_gcd_radical`, `v07_combinatorics`, `v07_stats_linreg`, `combinatorics_prob`, `phys_kinematics_energy`, `phys_dimcheck`, `chem_balance_dense` |
| **Kalkülüs, Fizik & Kimya (`L3`)** | 14 | `limit_lhopital`, `diff_dense`, `integrate_dense`, `definite_integral`, `taylor_dense`, `phys_thermo`, `phys_waves_optics`, `phys_fluids_em`, `chem_stoich_dense`, `chem_ph_buffer_ksp`, `chem_thermo_kinetics`, `partial_fractions`, `complex_quadratic`, `nonlinear_elementary` |
| **Lineer Cebir, Sayı Teorisi, Kanıt & İleri STEM (`L4`)** | 15 | `numeric_simpson_roots`, `matrix_rref_solve`, `matrix_det_inv`, `matrix_eig_matmul`, `nt_crt_xgcd_dioph`, `formal_proofs`, `comp_vieta_symmetric`, `comp_telescoping_sum`, `comp_ineq_amgm_cs`, `comp_mod_chain`, `comp_deg4_sys2_ode2`, `v07_limits_critical2d`, `phys_ode`, `phys_modern_vec`, `chem_advanced_v06` |
| **Çapraz Alan, Düşmanca/Recovery & Genişletilmiş STEM (`L4–L5`)** | 17 | `cross_chem_to_gas`, `cross_chem_to_thermo`, `cross_phys_to_complex`, `cross_unit_phys_calc`, `adv_distractor`, `adv_unsolvable_mismatch`, `adv_backtrack`, `adv_tir_recovery`, `math_geometry_analytic`, `math_prob_stochastic`, `phys_rotational_maxwell`, `chem_organic_mechanisms`, `math_trig_conics`, `math_discrete_graph_la`, `math_distributions_stats`, `phys_circuits_orbit_nuclear`, `chem_inorg_electro_stereo` |
| **Lisansüstü (`grad`)** | 5 | `grad_multivar_vec`, `grad_transforms_pde`, `grad_pure_math`, `grad_phys_theoretical`, `grad_chem_quantum` |
| **Doktora / Araştırma (`phd`, `L6`)** | 6 | `phd_diffgeom_lie` (2B–4B Ricci/Einstein + `su(3)`), `phd_func_analysis_ito`, `phd_qft_second_quant` (slashed Dirac, $\gamma^5$, Wick), `phd_gr_statmech_rg`, `phd_organomet_pericyclic` ($\eta^3$/$\eta^6$/M–M), `phd_retrosynth_quantchem` (`MolGraph` SMILES + CIP `R/S`/`E/Z`) |

---

## 5. Dürüst Sınırlar (Ne Yapmaz?)

- **Keyfi transandantal eşdeğerlik:** Richardson teoremi gereği keyfi sadeleştirilmemiş transandantal ifadelerin genel eşdeğerliği karar verilemezdir; `qedx-verify` sembolik sadeleştirme + `qedx-tcb` + adaptif/seed'li probing katmanlarını kullanır, karar verilemeyen durumları güvenli `Indeterminate` (reddedilmiş) olarak işaretler.
- **Kayan nokta kapsamı:** Cebir, RREF, Gröbner, birimler, Minkowski/Dirac, Wick, Lie/Betti ve stokiyometri tam `ExactRat` kullanır; logaritmik/trigonometrik/pH/Arrhenius gibi transandantal hesaplarda deterministik `f64` ve kritik noktalarda `Ball64` kuşatması kullanılır.
- **Lean 4 ortamı:** Yerel doğrulama Lean 4 `v4.37.1` çekirdeğiyle (Mathlib olmadan) canlı test edilmiştir; Mathlib gerektiren teoremler için `LeanVerifier(project_dir=..., allowed_imports=(...))` ile `lake env lean` ortamı bağlanmalıdır.
- **Kimya / Fizik kapsamı:** `MolGraph` 2B bağ-grafı ve CIP `R/S`–`E/Z` ataması yapar; 3B konformasyon enerjisi, moleküler dinamik veya DFT hesaplama motoru değildir.
- **Model eğitim kanıtı:** 76 aile + yeni derin motorların ve `STRICT_DOMAIN_VERBS` PRM paketinin **Bit4 1.08B** üzerindeki güncel GPU RLVR/OOD kazancı, `4×RTX 5090` eğitim koşusundan sonra ölçülecektir.

---

## 6. Bağımsız Adversarial & Metamorphic Doğrulama (`qedx.audit`)

- **Ajan-bağımsız şema (`crates/py/python/qedx/audit/episode.py`):** Gelecekteki `PhysicalWorldEpisode` / `ScientificEpisode` yapılarına doğrudan temel olan serileştirilebilir `ScientificEpisode` (`scientific_episode.v1`), ayrı `OracleVote`, `SutOutcome` ve 10'lu sonuç taksonomisi (`TRUE_ACCEPT`, `TRUE_REJECT`, `FALSE_ACCEPT`, `FALSE_REJECT`, `INDETERMINATE`, `TIMEOUT`, `UNSUPPORTED`, `NUMERICAL_INSTABILITY`, `ORACLE_DISAGREEMENT`, `MUTATION_INVALID`).
- **5-Oracle bağımsız doğrulama katmanı (`oracles.py`):** Saf Python `fractions.Fraction`, **SymPy `1.14.0`**, **mpmath `1.3.0` (100 basamak)**, **Z3 `5.5.0.0` (`QF_NRA` + `StrictDomain`)**, **RDKit `2026.9.3`** (rastgele atom sıralı SMILES, kanonik graf izomorfizmi, valans & CIP `R/S` / `E/Z`) ve canlı **Lean 4 `v4.37.1`**. Oracle'lar çeliştiğinde sessizce seçim yapmaz (`ORACLE_DISAGREEMENT`); mutasyon niyetiyle oracle çelişirse `MUTATION_INVALID` olarak ayrılır.
- **100-basamak `mpmath` `Ball64`/`WideBall` denetimi (`ball_audit.py`):** `0` kuşatma ihlali, `0` sıkılık ihlali, normal aralıkta en büyük aşırı-tahmin oranı **`1.509e-10`** (üst sınır `<= 1e-8`); `sqrt(exp(-800))`, `exp(-5000)*exp(5000)`, `ln(exp(-10000))`, Sterbenz `exp(-800).lo == 0.0` ve reel ana-dal korumaları doğrulandı.
- **Geniş tarama ve istatistiksel güven sınırları (`scripts/adversarial_oracle_suite.py --seed 2026 --scale large --strict`):**
  - Canlı TIR kapsama: **`134 / 134` (`100.0%`)**
  - **`293`** benzersiz normalize yapı · `N_inv = 151`, `N_val = 457` (dengeli negatifler: `chemistry_metamorphic` `N_inv=34`, `physics_metamorphic` `N_inv=30`)
  - **`FA = 0`**, **`FR = 0`**, **`CP95 Üst (FAR) = 1.96%`**, **`CP99 Üst (FAR) = 3.00%`**, `FRR CP95 = [0.0%, 0.8%]`, `Indet/OracleDis/MutInv/Tmo/Uns/Instab = 0`
- **6-Mutant Canary Mutation Score:** **`6 / 6` (`100.0%`)** mutant yakalandı (`ConstantZeroSut`, `ConstantOneSut`, `IdentitySut`, `WrongUnitSut`, `WrongSignSut`, `SmallSystematicDriftSut`; `47 / 48` kontrol killed).
- **Kalıcı regresyon korpusu:** `tests/regressions/adversarial_counterexamples.jsonl` (**`35 / 35`** kalıcı karşı-örnek; `crates/py/tests/test_adversarial_regressions.py` ile sıfır dış bağımlılıkla tekrar oynatılır).

---

## 7. Ajan-Bağımsız Bilimsel Keşif Kontratı (`qedx.discovery` / `discovery_episode.v1` & ADMG/SCM)

Tam spesifikasyon: [`docs/DISCOVERY_CONTRACT_V1.md`](DISCOVERY_CONTRACT_V1.md) (durum: **FROZEN v1.0**). `qedx` yalnızca bilimsel dünyayı, maliyetli fiziksel simülasyonu ve 4 aşamalı doğrulamayı sağlar; hipotez üretimi ve keşif bilişi tamamen dış ajana aittir.

- **Görev & İzomorfizm Kapsamı:** `7` görev ailesi (`law_discovery`, `cross_domain_transfer`, `counterfactual_physics`, `hypothesis_elimination`, `experiment_design`, `inverse_problem`, `scientific_uncertainty`), `14` izomorfizm sınıfı (`ID = 11` / `OOD = 3` ayrık), `76` epizot (`30` açık uçlu).
- **Güvenlik Duvarı & Sızıntı Testleri:** Opak `ep_<sha256>` kimlikler, `PublicSimulatorProxy` (sıfır `_world` erişimi), **`0` güvenlik duvarı sızıntısı** (`assert_no_leakage`); ampirik sızıntı sınıflandırıcısı (`leakage_audit.py`): aday-indeks CV doğruluk `0.237` (şans `0.250`), `cid_MI = 0.0`, `cdesc_MI = 0.0`, anonimleştirilmiş CV `0.000` (şans `0.100`), kasıtlı sızıntı canary `1.000`.
- **Miyop Olmayan Deney Tasarımı & Referanslar:** Kesin Bellman DP vs. açgözlü `EIG/cost` (`measure_knapsack_trap_gap`): `1.5000` vs. `1.0000` bit (`33.3%` fark). Yalnızca `PublicView` + `PublicSimulatorProxy` kullanan sanity harness: `RandomDesignAgent = 0.193`, `OverconfidentGuessAgent = 0.290`, `SpuriousTaylorAgent = 0.174` (`43` sahte uyum yakalandı), `ClosedLibrarySanityAgent = 1.000` (`8/8` çekimserlik).
- **Bağımsız Doğrulayıcı & Golden Fixture:** `verifier.py` ile `reference_verifier.py` arasında `56` çapraz kontrolde `0` uyuşmazlık; **`21 / 21` golden fixture** (`tests/fixtures/discovery_v1_golden.jsonl`).
- **Ayrı ADMG/SCM Uzantısı (`crates/py/python/qedx/discovery/admg_scm.py`):**
  - Küçük ADMG'lerde tam McKay-stili bölümleme-inceltme kanonikleştirmesi: **`0 / 120`** yeniden etiketleme hatası, `1,000` grafikte **`0`** WL-2 çarpışması.
  - **`4 / 4` Causal Twin** çifti (kovaryans + **Sliced KS** + **Energy Distance** + Gauss-dışı canary `KS = 0.0587`).
  - **`90`** çapraz-bağlam hücresi (`10` mekanizma-alan çifti × `3` birim × `3` gözlenebilirlik) ve `3` dik OOD ekseninde **`8`** OOD hücresi.
  - **5B `1K → 10K → 100K` yenilik eğrisi (`100K`):** `15,181` AST | `54,910` tam kanonik ADMG | `45,779` mekanizma | `41,821` 7-noktalı doz–yanıt davranışı | `3,093` grafik-türevli strateji profili.

