#![warn(clippy::all)]

use std::env;
use std::process;

use qedx_chem::{
    balance_reaction, faraday_electrolysis, gibbs_free_energy, huckel_mo, parse_smiles_formula,
    ph_weak_acid,
};
use qedx_core::{
    Bound, Budget, CriticalPointKind, EquationSolution, ExactInt, ExactRat, ExprArena, ExprNode,
    InequalityProof, LimitPoint, LimitValue, OdeForcing, PropProofResult, QuadMethod, RelOp,
    UniPoly, Verbosity, catalan, classify_critical_2d, combinations, diff, eval_expr_ball,
    expand_expr, extended_gcd, factorial, fft_1d, gradient, integrate, is_prime, laplace_transform,
    least_squares_qr, linear_regression, limit, lu_decompose, nintegrate_simpson, nroots_interval,
    parse_prop, partial_fractions, permutations, prime_factorize, prove_poly_nonneg, prove_prop,
    prove_sum_induction, qr_decompose, residue_at_pole, simplify, simplify_identities, solve_crt,
    solve_equation, solve_equation_complex, solve_inequality, solve_ode2_const_coeff,
    solve_system_2x2, substitute, summarize, svd_decompose, taylor_series, verify_graph,
};
use qedx_core::linalg::{LinearSolution, solve_linear_system};
use qedx_gen::{
    Compression, CurriculumProfile, DidacticConfig, DifficultyVec, Domain, FilterConfig,
    GenConfig, OutputFormat, ProseStepsMode, StreamGenConfig, TraceMode, filter_dataset,
    generate_batch_with, generate_didactic_batch, generate_didactic_stream, generate_stream,
};
use qedx_parse::{FormatKind, ParseMode, format_expr, format_step_graph, parse_expr};
use qedx_phys::{
    PhysVar, bohr_hydrogen_transition, classify_rlc, euler_lagrange, parse_dim_name,
    prove_dimensional_consistency, relativistic_kinematics, solve_harmonic_oscillator, solve_physics,
    solve_rc_charging,
};
use qedx_tcb::{check_antiderivative_str, check_poly_identity_str};
use qedx_units::{DimVec, Unit, convert_rat, lookup_unit};
use qedx_verify::{QtyTolerance, is_equiv_qty_str, is_equiv_str, score_math_steps_grounded};
use qedx_wasm::TirSession;
use qedx_wasm::matrix_api::{
    format_matrix_plain, format_vec_plain, parse_exact_matrix, parse_rat_vector,
};

fn print_usage() {
    eprintln!(
        "qedx-cli v0.8.5\n\
         Usage:\n\
         \tqedx-cli eval \"<expr>\" [--mode strict|lenient] [--verbosity compact|standard|pedagogic] [--format plain|latex|json|chatml]\n\
         \tqedx-cli convert <value> <from_unit> <to_unit>\n\
         \tqedx-cli solve \"<eq_or_ineq>\" [var] [--method formula|factor|square] [--complex]\n\
         \tqedx-cli expand \"<expr>\"\n\
         \tqedx-cli factor \"<poly>\" [var]\n\
         \tqedx-cli partial-fractions \"<numer>\" \"<denom>\" [var]\n\
         \tqedx-cli matrix rref|det|inv|nullspace|transpose|eig|lu|qr|svd \"<A>\" | lstsq \"<A>\" \"<b>\" | matmul \"<A>\" \"<B>\" | linsolve \"<A>\" \"<b>\"\n\
         \tqedx-cli lu \"<A>\" | qr \"<A>\" | fft \"<v1,v2,...>\"\n\
         \tqedx-cli stats \"<v1,v2,...>\" | linreg \"<x1,x2,...>\" \"<y1,y2,...>\"\n\
         \tqedx-cli critical2d \"<expr>\" [x] [y]\n\
         \tqedx-cli nintegrate \"<expr>\" [var] <a> <b>\n\
         \tqedx-cli nroots \"<expr>\" [var] <a> <b>\n\
         \tqedx-cli numtheory prime <n> | factor <n> | xgcd <a> <b> | crt \"<a1 mod m1; a2 mod m2>\"\n\
         \tqedx-cli factorial <n> | comb <n> <k> | perm <n> <k> | catalan <n>\n\
         \tqedx-cli sum \"<expr>\" <var> <lo> <hi> | prod \"<expr>\" <var> <lo> <hi>\n\
         \tqedx-cli diff \"<expr>\" [var]\n\
         \tqedx-cli grad \"<expr>\" <var1,var2,...>\n\
         \tqedx-cli sys2 \"<eq1>\" \"<eq2>\" [x] [y]\n\
         \tqedx-cli integrate \"<expr>\" [var]\n\
         \tqedx-cli limit \"<expr>\" <var> <point>\n\
         \tqedx-cli taylor \"<expr>\" <var> <center> <order>\n\
         \tqedx-cli prove prop \"<premises> |- <goal>\" | sos \"<poly>\" | induction \"<f(k)>\" \"<F(n)>\"\n\
         \tqedx-cli balance \"<reaction>\"\n\
         \tqedx-cli smiles \"<SMILES>\"\n\
         \tqedx-cli faraday <I_A> <t_s> <n_e> <M_g_mol>\n\
         \tqedx-cli chem-eq ph-weak <C> <Ka> | gibbs <dH_kJ> <dS_J_K> <T_K>\n\
         \tqedx-cli phys <target> --given \"m=2 kg,F=10 N,dx=10 m,v0=0 m/s\" [--all-paths]\n\
         \tqedx-cli relativity <mass_kg> <beta>\n\
         \tqedx-cli bohr <n_init> <n_final>\n\
         \tqedx-cli ode rlc <R> <L> <C> | rc <R> <C> <V0> | sho <m> <k> <x0> <v0>\n\
         \tqedx-cli ode2 <a> <b> <c> <y0> <dy0> [--const <k> | --exp <k,rate>]\n\
         \tqedx-cli dimcheck \"<lhs = rhs>\" --dims \"F=force,m=mass,a=accel\"\n\
         \tqedx-cli equiv \"<lhs>\" \"<rhs>\" [--qty] [--rel-tol <f64>]\n\
         \tqedx-cli prm \"<step1> || <step2> || ...\" [--problem \"<prompt>\"] [--reference \"<ans>\"]\n\
         \tqedx-cli gen --count <N> [--seed <u64>] [--shard <u32>] [--domain math|phys|chem|mixed] [--format textbook|chatml|jsonl] [--no-tir|--tir|--mixed-tir] [--curriculum easy|pretrain|balanced|hard|grad] [--out-dir <dir> --target-tokens <T> --shard-tokens <S> --compress zstd|none]\n\
         \tqedx-cli didactic --count <N> [--seed <u64>] [--out-dir <dir>] [--format jsonl|text] [--compress zstd|none]\n\
         \tqedx-cli filter --input <in.jsonl[.zst]> --out-pass <pass.jsonl[.zst]> [--out-reject <rej.jsonl[.zst]>] [--min-prm 0.85] [--reject-first-error] [--prose-steps extract|strict|skip] [--max-records <N>]\n\
         \tqedx-cli tcb poly \"<lhs>\" \"<rhs>\" | tcb antideriv \"<integrand>\" <var> \"<claimed>\"\n\
         \tqedx-cli ball \"<expr>\" | laplace \"<expr>\" [t] [s] | residue \"<expr>\" <z> <z0>\n\
         \tqedx-cli euler-lagrange \"<L>\" [q] [dq] | huckel <linear|cyclic> <n>\n\
         \tqedx-cli tir \"<cmd1>; <cmd2>\""
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(2);
    }

    match args[1].as_str() {
        "eval" => run_eval(&args[2..]),
        "convert" => run_convert(&args[2..]),
        "solve" => run_solve(&args[2..]),
        "balance" => run_balance(&args[2..]),
        "smiles" => run_smiles(&args[2..]),
        "faraday" => run_faraday(&args[2..]),
        "phys" => run_phys(&args[2..]),
        "relativity" => run_relativity(&args[2..]),
        "bohr" => run_bohr(&args[2..]),
        "dimcheck" => run_dimcheck(&args[2..]),
        "equiv" => run_equiv(&args[2..]),
        "prm" => run_prm(&args[2..]),
        "gen" => run_gen(&args[2..]),
        "didactic" => run_didactic(&args[2..]),
        "filter" => run_filter(&args[2..]),
        "tir" => run_tir(&args[2..]),
        "factor" => run_factor(&args[2..]),
        "expand" => run_expand(&args[2..]),
        "partial-fractions" => run_partial_fractions(&args[2..]),
        "matrix" => run_matrix(&args[2..]),
        "lu" => run_lu_direct(&args[2..]),
        "qr" => run_qr_direct(&args[2..]),
        "fft" => run_fft(&args[2..]),
        "nintegrate" => run_nintegrate(&args[2..]),
        "nroots" => run_nroots(&args[2..]),
        "numtheory" => run_numtheory(&args[2..]),
        "prove" => run_prove(&args[2..]),
        "chem-eq" => run_chem_eq(&args[2..]),
        "diff" => run_diff(&args[2..]),
        "grad" => run_grad(&args[2..]),
        "sys2" => run_sys2(&args[2..]),
        "integrate" => run_integrate(&args[2..]),
        "limit" => run_limit(&args[2..]),
        "taylor" => run_taylor(&args[2..]),
        "ode" => run_ode(&args[2..]),
        "ode2" => run_ode2(&args[2..]),
        "stats" => run_stats(&args[2..]),
        "linreg" => run_linreg(&args[2..]),
        "critical2d" => run_critical2d(&args[2..]),
        "factorial" => run_factorial(&args[2..]),
        "comb" => run_comb(&args[2..]),
        "perm" => run_perm(&args[2..]),
        "catalan" => run_catalan(&args[2..]),
        "sum" => run_sum_prod(&args[2..], false),
        "prod" => run_sum_prod(&args[2..], true),
        "tcb" => run_tcb(&args[2..]),
        "ball" => run_ball(&args[2..]),
        "laplace" => run_laplace(&args[2..]),
        "residue" => run_residue(&args[2..]),
        "euler-lagrange" => run_euler_lagrange(&args[2..]),
        "huckel" => run_huckel(&args[2..]),
        "-h" | "--help" => print_usage(),
        other => {
            eprintln!("Unknown subcommand: {other}");
            print_usage();
            process::exit(2);
        }
    }
}

fn run_eval(args: &[String]) {
    if args.is_empty() {
        eprintln!("Missing expression argument");
        print_usage();
        process::exit(2);
    }
    let expr_str = &args[0];
    let mut mode = ParseMode::Strict;
    let mut verbosity = Verbosity::Standard;
    let mut format = FormatKind::Plain;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--mode requires a value");
                    process::exit(2);
                };
                mode = match val.as_str() {
                    "strict" => ParseMode::Strict,
                    "lenient" => ParseMode::Lenient,
                    other => {
                        eprintln!("Unknown mode: {other}");
                        process::exit(2);
                    }
                };
            }
            "--verbosity" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--verbosity requires a value");
                    process::exit(2);
                };
                verbosity = match val.as_str() {
                    "compact" => Verbosity::Compact,
                    "standard" => Verbosity::Standard,
                    "pedagogic" => Verbosity::Pedagogic,
                    other => {
                        eprintln!("Unknown verbosity: {other}");
                        process::exit(2);
                    }
                };
            }
            "--format" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--format requires a value");
                    process::exit(2);
                };
                format = match val.as_str() {
                    "plain" => FormatKind::Plain,
                    "latex" => FormatKind::LaTeX,
                    "json" => FormatKind::Json,
                    "chatml" => FormatKind::ChatMl,
                    other => {
                        eprintln!("Unknown format: {other}");
                        process::exit(2);
                    }
                };
            }
            other => {
                eprintln!("Unknown option: {other}");
                process::exit(2);
            }
        }
        i += 1;
    }

    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let root = match parse_expr(expr_str, mode, &mut arena, &mut budget) {
        Ok(id) => id,
        Err(err) => {
            eprintln!("Parse error: {err}");
            process::exit(1);
        }
    };

    let graph = match simplify_identities(&mut arena, root, &mut budget) {
        Ok(g) => g,
        Err(err) => {
            eprintln!("Simplification error: {err}");
            process::exit(1);
        }
    };

    let verified = verify_graph(&arena, &graph, &mut budget);
    let rendered = format_step_graph(&arena, &graph, verbosity, format);
    println!("result: {}", format_expr(&arena, graph.final_expr, format));
    match verified {
        Ok(()) => println!("verified: true"),
        Err(err) => {
            println!("verified: false ({err})");
            process::exit(1);
        }
    }
    println!("{rendered}");
}

fn run_convert(args: &[String]) {
    if args.len() != 3 {
        eprintln!("Usage: qedx-cli convert <value> <from_unit> <to_unit>");
        process::exit(2);
    }

    let mut budget = Budget::default_native();
    let val = match parse_rat_or_decimal(&args[0], &mut budget) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("Invalid value '{}': {err}", args[0]);
            process::exit(1);
        }
    };
    let from = match lookup_unit(&args[1], &mut budget) {
        Ok(u) => u,
        Err(err) => {
            eprintln!("Invalid source unit '{}': {err}", args[1]);
            process::exit(1);
        }
    };
    let to = match lookup_unit(&args[2], &mut budget) {
        Ok(u) => u,
        Err(err) => {
            eprintln!("Invalid target unit '{}': {err}", args[2]);
            process::exit(1);
        }
    };

    match convert_rat(&val, &from, &to, &mut budget) {
        Ok(out) => {
            println!(
                "{val} {} = {out} {} (~{:.6} {})",
                from.symbol,
                to.symbol,
                out.to_f64_approx(),
                to.symbol
            );
        }
        Err(err) => {
            eprintln!("Conversion error: {err}");
            process::exit(1);
        }
    }
}

fn run_solve(args: &[String]) {
    if args.is_empty() {
        eprintln!("Missing equation/inequality argument");
        print_usage();
        process::exit(2);
    }
    let expr_str = &args[0];
    let mut var_name = "x".to_string();
    let mut method = QuadMethod::QuadraticFormula;
    let mut allow_complex = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--complex" => allow_complex = true,
            "--method" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--method requires a value");
                    process::exit(2);
                };
                method = match val.as_str() {
                    "formula" => QuadMethod::QuadraticFormula,
                    "factor" => QuadMethod::Factoring,
                    "square" => QuadMethod::CompletingSquare,
                    other => {
                        eprintln!("Unknown method: {other}");
                        process::exit(2);
                    }
                };
            }
            pos_arg if !pos_arg.starts_with("--") => {
                var_name = pos_arg.to_string();
            }
            other => {
                eprintln!("Unknown option: {other}");
                process::exit(2);
            }
        }
        i += 1;
    }

    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let parsed = match parse_expr(expr_str, ParseMode::Lenient, &mut arena, &mut budget) {
        Ok(id) => id,
        Err(err) => {
            eprintln!("Parse error: {err}");
            process::exit(1);
        }
    };

    let sym = arena.intern_sym(&var_name);
    let (op, lhs, rhs) = match arena.node(parsed).clone() {
        ExprNode::Rel(op, l, r) => (op, l, r),
        _ => (RelOp::Eq, parsed, arena.int(0, &mut budget).unwrap()),
    };

    if op == RelOp::Eq {
        let solved = if allow_complex {
            solve_equation_complex(&mut arena, lhs, rhs, sym, method, &mut budget)
        } else {
            solve_equation(&mut arena, lhs, rhs, sym, method, &mut budget)
        };
        match solved {
            Ok(res) => {
                println!("method: {}", res.method_used);
                for st in &res.steps {
                    println!("  [{}] {}", st.rule, st.description);
                }
                match res.solution {
                    EquationSolution::AllReals => println!("{var_name} in (-inf, +inf)"),
                    EquationSolution::NoRealSolution => println!("{var_name} in {{}} (no real solution)"),
                    EquationSolution::Roots(roots) => {
                        let rendered: Vec<String> = roots
                            .iter()
                            .map(|&r| format_expr(&arena, r, FormatKind::Plain))
                            .collect();
                        println!("{var_name} in {{{}}}", rendered.join(", "));
                    }
                }
            }
            Err(err) => {
                eprintln!("Solve error: {err}");
                process::exit(1);
            }
        }
    } else {
        match solve_inequality(&mut arena, op, lhs, rhs, sym, &mut budget) {
            Ok(iset) => {
                if iset.0.is_empty() {
                    println!("{var_name} in {{}} (empty)");
                } else {
                    let parts: Vec<String> = iset
                        .0
                        .iter()
                        .map(|iv| {
                            let (lb, ls) = match iv.low {
                                Bound::NegInf => ('(', "-inf".to_string()),
                                Bound::PosInf => ('(', "+inf".to_string()),
                                Bound::Open(e) => ('(', format_expr(&arena, e, FormatKind::Plain)),
                                Bound::Closed(e) => ('[', format_expr(&arena, e, FormatKind::Plain)),
                            };
                            let (rb, rs) = match iv.high {
                                Bound::NegInf => (')', "-inf".to_string()),
                                Bound::PosInf => (')', "+inf".to_string()),
                                Bound::Open(e) => (')', format_expr(&arena, e, FormatKind::Plain)),
                                Bound::Closed(e) => (']', format_expr(&arena, e, FormatKind::Plain)),
                            };
                            format!("{lb}{ls}, {rs}{rb}")
                        })
                        .collect();
                    println!("{var_name} in {}", parts.join(" U "));
                }
            }
            Err(err) => {
                eprintln!("Inequality error: {err}");
                process::exit(1);
            }
        }
    }
}

fn run_balance(args: &[String]) {
    if args.is_empty() {
        eprintln!("Missing reaction string");
        print_usage();
        process::exit(2);
    }
    let mut budget = Budget::default_native();
    match balance_reaction(&args[0], &mut budget) {
        Ok(balanced) => {
            println!("{balanced}");
            println!(
                "rref_ops: {}, conservation_verified: true",
                balanced.rref_steps
            );
        }
        Err(err) => {
            eprintln!("Balance error: {err}");
            process::exit(1);
        }
    }
}

fn run_phys(args: &[String]) {
    if args.is_empty() {
        eprintln!("Missing target variable");
        print_usage();
        process::exit(2);
    }
    let Some(target) = PhysVar::from_symbol(&args[0]) else {
        eprintln!("Unknown physics variable '{}'", args[0]);
        process::exit(1);
    };

    let mut given_str = String::new();
    let mut max_paths = 1usize;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--given" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--given requires a value");
                    process::exit(2);
                };
                given_str = val.clone();
            }
            "--all-paths" => {
                max_paths = 4;
            }
            other => {
                eprintln!("Unknown option: {other}");
                process::exit(2);
            }
        }
        i += 1;
    }

    let mut budget = Budget::default_native();
    let mut givens: Vec<(PhysVar, ExactRat, Unit)> = Vec::new();
    if !given_str.is_empty() {
        for item in given_str.split(',') {
            let Some((lhs, rhs)) = item.split_once('=') else {
                eprintln!("Invalid given entry '{item}' (expected var=val unit)");
                process::exit(2);
            };
            let Some(pv) = PhysVar::from_symbol(lhs.trim()) else {
                eprintln!("Unknown physics variable '{}'", lhs.trim());
                process::exit(1);
            };
            let mut parts = rhs.split_whitespace();
            let Some(val_s) = parts.next() else {
                eprintln!("Missing numeric value in '{item}'");
                process::exit(2);
            };
            let unit_s = parts.next().unwrap_or("1");
            let val = match parse_rat_or_decimal(val_s, &mut budget) {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("Invalid number '{val_s}': {err}");
                    process::exit(1);
                }
            };
            let unit = match lookup_unit(unit_s, &mut budget) {
                Ok(u) => u,
                Err(err) => {
                    eprintln!("Invalid unit '{unit_s}': {err}");
                    process::exit(1);
                }
            };
            givens.push((pv, val, unit));
        }
    }

    let mut arena = ExprArena::new();
    match solve_physics(&mut arena, &givens, target, max_paths, &mut budget) {
        Ok(paths) => {
            for (idx, path) in paths.iter().enumerate() {
                println!(
                    "Path {}: {} = {} {}",
                    idx + 1,
                    target.symbol(),
                    format_expr(&arena, path.final_expr, FormatKind::Plain),
                    path.si_unit.symbol
                );
                for st in &path.steps {
                    println!(
                        "  [{}] -> {} = {}",
                        st.law.formula_str(),
                        st.solved_var.symbol(),
                        format_expr(&arena, st.value_expr, FormatKind::Plain)
                    );
                }
                for note in &path.pruned_notes {
                    println!("  note: {note}");
                }
            }
        }
        Err(err) => {
            eprintln!("Physics error: {err}");
            process::exit(1);
        }
    }
}

fn run_dimcheck(args: &[String]) {
    if args.is_empty() {
        eprintln!("Missing equation argument");
        print_usage();
        process::exit(2);
    }
    let rel_str = &args[0];
    let mut dims_str = String::new();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dims" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--dims requires a value");
                    process::exit(2);
                };
                dims_str = val.clone();
            }
            other => {
                eprintln!("Unknown option: {other}");
                process::exit(2);
            }
        }
        i += 1;
    }

    let mut var_dims: Vec<(String, DimVec)> = Vec::new();
    for pair in dims_str.split(',').filter(|s| !s.trim().is_empty()) {
        let Some((var, dname)) = pair.split_once('=') else {
            eprintln!("Invalid --dims entry '{pair}'");
            process::exit(2);
        };
        let Some(dv) = parse_dim_name(dname) else {
            eprintln!("Unknown dimension name '{}'", dname.trim());
            process::exit(1);
        };
        var_dims.push((var.trim().to_string(), dv));
    }

    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let rel = match parse_expr(rel_str, ParseMode::Lenient, &mut arena, &mut budget) {
        Ok(id) => id,
        Err(err) => {
            eprintln!("Parse error: {err}");
            process::exit(1);
        }
    };

    let res = prove_dimensional_consistency(&arena, rel, &var_dims);
    println!("valid: {}", res.valid);
    for step in &res.steps {
        println!("  {step}");
    }
    if let Some(reason) = res.reason {
        println!("reason: {reason}");
    }
}

fn run_equiv(args: &[String]) {
    if args.len() < 2 {
        eprintln!("Usage: qedx-cli equiv \"<lhs>\" \"<rhs>\" [--qty] [--rel-tol <f64>]");
        process::exit(2);
    }
    let lhs = &args[0];
    let rhs = &args[1];
    let mut qty = false;
    let mut rel_tol = 0.0_f64;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--qty" => qty = true,
            "--rel-tol" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--rel-tol requires a value");
                    process::exit(2);
                };
                rel_tol = val.parse().unwrap_or_else(|_| {
                    eprintln!("Invalid float '{val}'");
                    process::exit(2);
                });
            }
            other => {
                eprintln!("Unknown option: {other}");
                process::exit(2);
            }
        }
        i += 1;
    }

    let mut budget = Budget::default_native();
    let res = if qty {
        let tol = QtyTolerance {
            rel_tol,
            abs_tol: if rel_tol > 0.0 { 1e-12 } else { 0.0 },
            check_sig_figs: false,
        };
        is_equiv_qty_str(lhs, rhs, tol, &mut budget)
    } else {
        is_equiv_str(lhs, rhs, &mut budget)
    };
    println!("equivalent: {}", res.equivalent);
    println!("method: {}", res.method);
    println!("status: {:?}", res.status);
}

fn run_prm(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: qedx-cli prm \"<step1> || <step2> || ...\" [--problem \"<p>\"] [--reference \"<r>\"]");
        process::exit(2);
    }
    let mut step_args: Vec<&str> = Vec::new();
    let mut problem: Option<&str> = None;
    let mut reference: Option<&str> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--problem" => {
                i += 1;
                problem = args.get(i).map(String::as_str);
            }
            "--reference" => {
                i += 1;
                reference = args.get(i).map(String::as_str);
            }
            s => step_args.push(s),
        }
        i += 1;
    }
    let joined = step_args.join(" ");
    let steps: Vec<&str> = joined
        .split("||")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let mut budget = Budget::default_native();
    let report = score_math_steps_grounded(&steps, problem, reference, &mut budget);
    println!("overall_score: {:.4}", report.overall_score);
    println!("first_error_step: {:?}", report.first_error_step);
    for s in &report.step_scores {
        println!(
            "  step {} -> {}: soundness={:.2} progress={:.2} bridgeability={:.2} [{:?}] {}",
            s.step_index,
            s.step_index + 1,
            s.soundness,
            s.progress,
            s.bridgeability,
            s.error_kind,
            s.note
        );
    }
}

fn run_gen(args: &[String]) {
    let mut count = 5usize;
    let mut seed = 42u64;
    let mut shard_id = 0u32;
    let mut domain = Domain::Mixed;
    let mut format = OutputFormat::ChatMl;
    let mut trace_mode = TraceMode::Mixed;
    let mut curriculum = CurriculumProfile::Balanced;
    let mut out_dir: Option<String> = None;
    let mut target_tokens = 10_000_000u64;
    let mut shard_tokens = 5_000_000u64;
    let mut compression = Compression::Zstd;
    let mut max_samples: Option<u64> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--count" => {
                i += 1;
                count = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                    eprintln!("--count requires a positive integer");
                    process::exit(2);
                });
                max_samples = Some(count as u64);
            }
            "--seed" => {
                i += 1;
                seed = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                    eprintln!("--seed requires a u64");
                    process::exit(2);
                });
            }
            "--shard" => {
                i += 1;
                shard_id = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                    eprintln!("--shard requires a u32");
                    process::exit(2);
                });
            }
            "--domain" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("--domain requires a value");
                    process::exit(2);
                };
                domain = match val.as_str() {
                    "math" => Domain::Math,
                    "phys" | "physics" => Domain::Physics,
                    "chem" | "chemistry" => Domain::Chemistry,
                    "mixed" => Domain::Mixed,
                    other => {
                        eprintln!("Unknown domain: {other}");
                        process::exit(2);
                    }
                };
            }
            "--format" => {
                i += 1;
                format = match args.get(i).map(String::as_str) {
                    Some("textbook") => OutputFormat::Textbook,
                    Some("chatml") => OutputFormat::ChatMl,
                    Some("jsonl") => OutputFormat::Jsonl,
                    _ => {
                        eprintln!("--format must be textbook, chatml, or jsonl");
                        process::exit(2);
                    }
                };
            }
            "--no-tir" => trace_mode = TraceMode::PureCoT,
            "--tir" => trace_mode = TraceMode::Tir,
            "--mixed-tir" => trace_mode = TraceMode::Mixed,
            "--curriculum" => {
                i += 1;
                curriculum = match args.get(i).map(String::as_str) {
                    Some("easy") => CurriculumProfile::Easy,
                    Some("pretrain") => CurriculumProfile::Pretrain,
                    Some("balanced") => CurriculumProfile::Balanced,
                    Some("hard") => CurriculumProfile::Hard,
                    Some("grad") => CurriculumProfile::Grad,
                    _ => {
                        eprintln!("--curriculum must be easy, pretrain, balanced, hard, or grad");
                        process::exit(2);
                    }
                };
            }
            "--out-dir" => {
                i += 1;
                out_dir = args.get(i).cloned();
                if out_dir.is_none() {
                    eprintln!("--out-dir requires a directory path");
                    process::exit(2);
                }
            }
            "--target-tokens" => {
                i += 1;
                target_tokens = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                    eprintln!("--target-tokens requires a u64");
                    process::exit(2);
                });
            }
            "--shard-tokens" => {
                i += 1;
                shard_tokens = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                    eprintln!("--shard-tokens requires a u64");
                    process::exit(2);
                });
            }
            "--compress" => {
                i += 1;
                compression = match args.get(i).map(String::as_str) {
                    Some("zstd") => Compression::Zstd,
                    Some("none") => Compression::None,
                    _ => {
                        eprintln!("--compress must be zstd or none");
                        process::exit(2);
                    }
                };
            }
            other => {
                eprintln!("Unknown option: {other}");
                process::exit(2);
            }
        }
        i += 1;
    }

    if let Some(dir) = out_dir {
        let stream_cfg = StreamGenConfig {
            out_dir: dir,
            seed,
            start_shard_id: shard_id,
            target_tokens,
            shard_tokens,
            chunk_size: 16_384,
            domain,
            format,
            trace_mode,
            curriculum,
            compression,
            max_samples,
        };
        match generate_stream(&stream_cfg) {
            Ok(m) => {
                let boxed_cnt = m.by_answer_style.get("boxed").copied().unwrap_or(0);
                let boxed_pct = if m.total_samples == 0 {
                    0.0
                } else {
                    100.0 * (boxed_cnt as f64) / (m.total_samples as f64)
                };
                let top_dup = m
                    .dedup_rejects_by_family
                    .iter()
                    .max_by_key(|(_, v)| *v)
                    .map_or_else(|| String::from("none"), |(k, v)| format!("{k}:{v}"));
                println!(
                    "stream done: samples={} approx_tokens={} shards={} elapsed={:.2}s ({:.0} tok/s) boxed={:.1}% dedup_rej={} (top={}) quota_rej={}",
                    m.total_samples,
                    m.total_approx_tokens,
                    m.shards.len(),
                    m.elapsed_secs,
                    m.tokens_per_sec,
                    boxed_pct,
                    m.dedup_rejects,
                    top_dup,
                    m.quota_rejects
                );
            }
            Err(err) => {
                eprintln!("Stream generation failed: {err}");
                process::exit(1);
            }
        }
        return;
    }

    let cfg = GenConfig {
        seed,
        shard_id,
        count,
        domain,
        difficulty: DifficultyVec {
            include_tir: trace_mode != TraceMode::PureCoT,
            ..DifficultyVec::default()
        },
    };
    let batch = generate_batch_with(&cfg, trace_mode, curriculum);
    for sample in batch {
        match format {
            OutputFormat::Jsonl => println!("{}", sample.to_jsonl()),
            OutputFormat::Textbook => {
                println!(
                    "--- #{} [{} / {} / tier={} / {}] ---",
                    sample.id, sample.domain, sample.family, sample.difficulty_tier, sample.answer_style
                );
                println!("{}\n", sample.to_textbook());
            }
            OutputFormat::ChatMl => {
                println!(
                    "--- #{} [{} / {} / {}] ---",
                    sample.id, sample.domain, sample.family, sample.style
                );
                println!("{}\n", sample.to_chatml());
            }
        }
    }
}

fn run_didactic(args: &[String]) {
    let mut count = 16usize;
    let mut seed = 42u64;
    let mut out_dir: Option<String> = None;
    let mut as_text = false;
    let mut compression = Compression::Zstd;
    let mut shard_docs = 10_000usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--count" => {
                i += 1;
                count = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                    eprintln!("--count requires a positive integer");
                    process::exit(2);
                });
            }
            "--seed" => {
                i += 1;
                seed = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
                    eprintln!("--seed requires a u64");
                    process::exit(2);
                });
            }
            "--shard-docs" => {
                i += 1;
                shard_docs = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(10_000);
            }
            "--out-dir" => {
                i += 1;
                out_dir = args.get(i).cloned();
            }
            "--format" => {
                i += 1;
                as_text = match args.get(i).map(String::as_str) {
                    Some("text" | "txt") => true,
                    Some("jsonl") => false,
                    _ => {
                        eprintln!("--format must be jsonl or text");
                        process::exit(2);
                    }
                };
            }
            "--compress" => {
                i += 1;
                compression = match args.get(i).map(String::as_str) {
                    Some("zstd") => Compression::Zstd,
                    Some("none") => Compression::None,
                    _ => {
                        eprintln!("--compress must be zstd or none");
                        process::exit(2);
                    }
                };
            }
            other => {
                eprintln!("Unknown didactic option: {other}");
                process::exit(2);
            }
        }
        i += 1;
    }

    if let Some(dir) = out_dir {
        match generate_didactic_stream(&dir, seed, count, shard_docs, as_text, compression, &[]) {
            Ok(m) => println!(
                "didactic stream done: docs={} approx_tokens={} shards={} dup8={:.5} elapsed={:.2}s",
                m.total_docs, m.total_approx_tokens, m.shards.len(), m.derivation_8gram_dup_rate, m.elapsed_secs
            ),
            Err(err) => {
                eprintln!("Didactic stream error: {err}");
                process::exit(1);
            }
        }
        return;
    }

    let cfg = DidacticConfig {
        seed,
        count,
        families: Vec::new(),
        check_prm: true,
    };
    for doc in generate_didactic_batch(&cfg) {
        if as_text {
            println!("{}\n", doc.text);
        } else {
            println!("{}", doc.to_jsonl());
        }
    }
}

fn run_filter(args: &[String]) {
    let mut input_path: Option<String> = None;
    let mut out_pass: Option<String> = None;
    let mut out_reject: Option<String> = None;
    let mut min_prm = 0.85_f64;
    let mut reject_first_error = false;
    let mut max_records: Option<usize> = None;
    let mut prose_steps_mode = ProseStepsMode::Extract;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => {
                i += 1;
                input_path = args.get(i).cloned();
            }
            "--out-pass" => {
                i += 1;
                out_pass = args.get(i).cloned();
            }
            "--out-reject" => {
                i += 1;
                out_reject = args.get(i).cloned();
            }
            "--min-prm" => {
                i += 1;
                min_prm = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0.85);
            }
            "--reject-first-error" => reject_first_error = true,
            "--max-records" => {
                i += 1;
                max_records = args.get(i).and_then(|s| s.parse().ok());
            }
            "--prose-steps" => {
                i += 1;
                prose_steps_mode = match args.get(i).map(String::as_str) {
                    Some("strict") => ProseStepsMode::Strict,
                    Some("extract") => ProseStepsMode::Extract,
                    Some("extract-strict") | Some("extract_strict") => ProseStepsMode::ExtractStrict,
                    Some("skip") => ProseStepsMode::Skip,
                    _ => {
                        eprintln!("--prose-steps must be extract, extract-strict, strict, or skip");
                        process::exit(2);
                    }
                };
            }
            other => {
                eprintln!("Unknown filter option: {other}");
                process::exit(2);
            }
        }
        i += 1;
    }

    let (Some(input_path), Some(out_pass)) = (input_path, out_pass) else {
        eprintln!(
            "Usage: qedx-cli filter --input <in.jsonl[.zst]> --out-pass <pass.jsonl[.zst]> [--out-reject <rej.jsonl[.zst]>] [--min-prm 0.85] [--reject-first-error] [--prose-steps extract|strict|skip] [--max-records <N>]"
        );
        process::exit(2);
    };

    let cfg = FilterConfig {
        input_path,
        out_pass,
        out_reject,
        min_prm,
        reject_first_error,
        max_records,
        prose_steps_mode,
    };
    match filter_dataset(&cfg) {
        Ok(rep) => {
            println!(
                "filter done: total={} passed={} rejected={} prose_skipped={} elapsed={:.2}s reasons={:?}",
                rep.total_records,
                rep.passed_records,
                rep.rejected_records,
                rep.prose_steps_skipped,
                rep.elapsed_secs,
                rep.reject_reasons
            );
        }
        Err(err) => {
            eprintln!("Filter error: {err}");
            process::exit(1);
        }
    }
}

fn split_top_level_semicolons(script: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut paren: i32 = 0;
    let mut bracket: i32 = 0;
    let mut start = 0usize;
    for (idx, ch) in script.char_indices() {
        match ch {
            '(' => paren += 1,
            ')' => paren = (paren - 1).max(0),
            '[' => bracket += 1,
            ']' => bracket = (bracket - 1).max(0),
            ';' if paren == 0 && bracket == 0 => {
                let seg = script[start..idx].trim();
                if !seg.is_empty() {
                    out.push(seg);
                }
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = script[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

fn run_tir(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: qedx-cli tir \"<cmd1>; <cmd2>\"");
        process::exit(2);
    }
    let script = args.join(" ");
    let mut session = TirSession::new();
    for cmd in split_top_level_semicolons(&script) {
        let out = session.exec(cmd);
        println!("<c>{cmd}</c> -> {out}");
    }
}

fn run_factor(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: qedx-cli factor \"<poly>\" [var]");
        process::exit(2);
    }
    let var_name = args.get(1).map_or("x", String::as_str);
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let expr = match parse_expr(&args[0], ParseMode::Lenient, &mut arena, &mut budget) {
        Ok(id) => id,
        Err(err) => {
            eprintln!("Parse error: {err}");
            process::exit(1);
        }
    };
    let sym = arena.intern_sym(var_name);
    let poly = match UniPoly::from_expr(&arena, expr, sym, &mut budget) {
        Ok(Some(p)) => p,
        Ok(None) => {
            eprintln!("Expression is not a univariate rational polynomial in '{var_name}'");
            process::exit(1);
        }
        Err(err) => {
            eprintln!("Error: {err}");
            process::exit(1);
        }
    };
    match poly.factor_over_q(&mut budget) {
        Ok(fact) => println!("{}", fact.format_plain(var_name)),
        Err(err) => {
            eprintln!("Factorization error: {err}");
            process::exit(1);
        }
    }
}

fn run_prove(args: &[String]) {
    if args.len() < 2 {
        eprintln!("Usage: qedx-cli prove prop|sos|induction ...");
        process::exit(2);
    }
    let mut budget = Budget::default_native();
    match args[0].as_str() {
        "prop" => {
            let text = args[1..].join(" ");
            let (prem_str, goal_str) = text.split_once("|-").unwrap_or(("", &text));
            let mut premises = Vec::new();
            for p in prem_str.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                match parse_prop(p) {
                    Ok(prop) => premises.push(prop),
                    Err(err) => {
                        eprintln!("Parse error in premise '{p}': {err}");
                        process::exit(1);
                    }
                }
            }
            let goal = match parse_prop(goal_str.trim()) {
                Ok(g) => g,
                Err(err) => {
                    eprintln!("Parse error in goal: {err}");
                    process::exit(1);
                }
            };
            match prove_prop(&premises, &goal, &mut budget) {
                Ok(PropProofResult::Valid { steps, .. }) => {
                    println!("valid: true");
                    for s in steps {
                        println!("  {s}");
                    }
                }
                Ok(PropProofResult::Refuted { counterexample, note }) => {
                    println!("valid: false ({note})");
                    println!("counterexample: {counterexample:?}");
                }
                Err(err) => {
                    eprintln!("Proof error: {err}");
                    process::exit(1);
                }
            }
        }
        "sos" => {
            let mut arena = ExprArena::new();
            let expr = match parse_expr(&args[1], ParseMode::Lenient, &mut arena, &mut budget) {
                Ok(id) => id,
                Err(err) => {
                    eprintln!("Parse error: {err}");
                    process::exit(1);
                }
            };
            let var_name = args.get(2).map_or("x", String::as_str);
            let sym = arena.intern_sym(var_name);
            let poly = match UniPoly::from_expr(&arena, expr, sym, &mut budget) {
                Ok(Some(p)) => p,
                _ => {
                    eprintln!("Expected univariate rational polynomial in '{var_name}'");
                    process::exit(1);
                }
            };
            match prove_poly_nonneg(&poly, &mut budget) {
                Ok(InequalityProof::Proved { explanation, .. }) => {
                    println!("proved: true");
                    println!("  {explanation}");
                }
                Ok(InequalityProof::Refuted {
                    counterexample,
                    value,
                    explanation,
                }) => {
                    println!("proved: false (x={counterexample} -> {value})");
                    println!("  {explanation}");
                }
                Err(err) => {
                    eprintln!("SOS error: {err}");
                    process::exit(1);
                }
            }
        }
        "induction" => {
            if args.len() < 3 {
                eprintln!("Usage: qedx-cli prove induction \"<f(k)>\" \"<F(n)>\"");
                process::exit(2);
            }
            let mut arena = ExprArena::new();
            let term_e = parse_expr(&args[1], ParseMode::Lenient, &mut arena, &mut budget)
                .unwrap_or_else(|e| {
                    eprintln!("Parse error: {e}");
                    process::exit(1);
                });
            let closed_e = parse_expr(&args[2], ParseMode::Lenient, &mut arena, &mut budget)
                .unwrap_or_else(|e| {
                    eprintln!("Parse error: {e}");
                    process::exit(1);
                });
            let k_sym = arena.intern_sym("k");
            let n_sym = arena.intern_sym("n");
            let term_p = UniPoly::from_expr(&arena, term_e, k_sym, &mut budget)
                .ok()
                .flatten()
                .unwrap_or_else(|| {
                    eprintln!("f(k) must be a polynomial in k");
                    process::exit(1);
                });
            let closed_p = UniPoly::from_expr(&arena, closed_e, n_sym, &mut budget)
                .ok()
                .flatten()
                .unwrap_or_else(|| {
                    eprintln!("F(n) must be a polynomial in n");
                    process::exit(1);
                });
            match prove_sum_induction(&term_p, &closed_p, &mut budget) {
                Ok(res) => {
                    println!("valid: {}", res.valid);
                    println!("  {}", res.base_case_note);
                    println!("  {}", res.inductive_step_note);
                    if let Some(ce) = res.counterexample_n {
                        println!("  counterexample n = {ce}");
                    }
                }
                Err(err) => {
                    eprintln!("Induction error: {err}");
                    process::exit(1);
                }
            }
        }
        other => {
            eprintln!("Unknown prove subcommand: {other}");
            process::exit(2);
        }
    }
}

fn run_chem_eq(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: qedx-cli chem-eq ph-weak <C> <Ka> | gibbs <dH_kJ> <dS_J_K> <T_K>");
        process::exit(2);
    }
    let mut budget = Budget::default_native();
    match args[0].as_str() {
        "ph-weak" => {
            if args.len() != 3 {
                eprintln!("Usage: qedx-cli chem-eq ph-weak <C> <Ka>");
                process::exit(2);
            }
            let c: f64 = args[1].parse().unwrap_or_else(|_| process::exit(2));
            let ka: f64 = args[2].parse().unwrap_or_else(|_| process::exit(2));
            match ph_weak_acid(c, ka) {
                Ok(res) => println!("pH={:.4}, pOH={:.4}, [H+]={:.6e} M", res.ph, res.poh, res.h_plus_m),
                Err(err) => {
                    eprintln!("Chem error: {err}");
                    process::exit(1);
                }
            }
        }
        "gibbs" => {
            if args.len() != 4 {
                eprintln!("Usage: qedx-cli chem-eq gibbs <dH_kJ> <dS_J_K> <T_K>");
                process::exit(2);
            }
            let dh_kj = parse_rat_or_decimal(&args[1], &mut budget).unwrap();
            let dh_j = dh_kj.mul(&ExactRat::from_i32(1000), &mut budget).unwrap();
            let ds_j = parse_rat_or_decimal(&args[2], &mut budget).unwrap();
            let t_k = parse_rat_or_decimal(&args[3], &mut budget).unwrap();
            match gibbs_free_energy(&dh_j, &ds_j, &t_k, &mut budget) {
                Ok(res) => {
                    println!(
                        "dG = {} J/mol ({:.2} kJ/mol), {:?}, regime: {}",
                        res.delta_g_j_mol,
                        res.delta_g_j_mol.to_f64_approx() / 1000.0,
                        res.spontaneity,
                        res.spontaneous_regime
                    );
                    if let Some(ts) = res.crossover_temp_k {
                        println!("T* = {ts} K (~{:.2} K)", ts.to_f64_approx());
                    }
                }
                Err(err) => {
                    eprintln!("Gibbs error: {err}");
                    process::exit(1);
                }
            }
        }
        other => {
            eprintln!("Unknown chem-eq subcommand: {other}");
            process::exit(2);
        }
    }
}

fn run_diff(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: qedx-cli diff \"<expr>\" [var]");
        process::exit(2);
    }
    let var_name = args.get(1).map_or("x", String::as_str);
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let expr = parse_expr(&args[0], ParseMode::Lenient, &mut arena, &mut budget).unwrap_or_else(|e| {
        eprintln!("Parse error: {e}");
        process::exit(1);
    });
    let var = arena.intern_sym(var_name);
    match diff(&mut arena, expr, var, &mut budget) {
        Ok(d) => println!("{}", format_expr(&arena, d, FormatKind::Plain)),
        Err(err) => {
            eprintln!("Diff error: {err}");
            process::exit(1);
        }
    }
}

fn run_integrate(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: qedx-cli integrate \"<expr>\" [var]");
        process::exit(2);
    }
    let var_name = args.get(1).map_or("x", String::as_str);
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let expr = parse_expr(&args[0], ParseMode::Lenient, &mut arena, &mut budget).unwrap_or_else(|e| {
        eprintln!("Parse error: {e}");
        process::exit(1);
    });
    let var = arena.intern_sym(var_name);
    match integrate(&mut arena, expr, var, &mut budget) {
        Ok(res) => {
            println!("method: {}", res.method);
            println!("{} + C", format_expr(&arena, res.antiderivative, FormatKind::Plain));
        }
        Err(err) => {
            eprintln!("Integrate error: {err}");
            process::exit(1);
        }
    }
}

fn run_limit(args: &[String]) {
    if args.len() != 3 {
        eprintln!("Usage: qedx-cli limit \"<expr>\" <var> <point>");
        process::exit(2);
    }
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let expr = parse_expr(&args[0], ParseMode::Lenient, &mut arena, &mut budget).unwrap_or_else(|e| {
        eprintln!("Parse error: {e}");
        process::exit(1);
    });
    let var = arena.intern_sym(&args[1]);
    let pt = match args[2].as_str() {
        "inf" | "+inf" | "oo" => LimitPoint::PosInf,
        "-inf" | "-oo" => LimitPoint::NegInf,
        s if s.ends_with('+') => {
            let core = s.strip_suffix('+').unwrap_or(s).trim();
            LimitPoint::FromRight(parse_rat_or_decimal(core, &mut budget).unwrap())
        }
        s if s.ends_with('-') => {
            let core = s.strip_suffix('-').unwrap_or(s).trim();
            LimitPoint::FromLeft(parse_rat_or_decimal(core, &mut budget).unwrap())
        }
        s => LimitPoint::Finite(parse_rat_or_decimal(s, &mut budget).unwrap()),
    };
    match limit(&mut arena, expr, var, pt, &mut budget) {
        Ok(LimitValue::Finite(id)) => println!("{}", format_expr(&arena, id, FormatKind::Plain)),
        Ok(LimitValue::PosInf) => println!("+inf"),
        Ok(LimitValue::NegInf) => println!("-inf"),
        Ok(LimitValue::DoesNotExist) => println!("DNE"),
        Ok(LimitValue::Indeterminate) => println!("indeterminate"),
        Err(err) => {
            eprintln!("Limit error: {err}");
            process::exit(1);
        }
    }
}

fn run_taylor(args: &[String]) {
    if args.len() != 4 {
        eprintln!("Usage: qedx-cli taylor \"<expr>\" <var> <center> <order>");
        process::exit(2);
    }
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let expr = parse_expr(&args[0], ParseMode::Lenient, &mut arena, &mut budget).unwrap_or_else(|e| {
        eprintln!("Parse error: {e}");
        process::exit(1);
    });
    let var = arena.intern_sym(&args[1]);
    let center = parse_rat_or_decimal(&args[2], &mut budget).unwrap();
    let order: u32 = args[3].parse().unwrap_or(4);
    match taylor_series(&mut arena, expr, var, &center, order, &mut budget) {
        Ok(poly) => println!("{}", format_expr(&arena, poly, FormatKind::Plain)),
        Err(err) => {
            eprintln!("Taylor error: {err}");
            process::exit(1);
        }
    }
}

fn run_ode(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: qedx-cli ode rlc <R> <L> <C> | rc <R> <C> <V0> | sho <m> <k> <x0> <v0>");
        process::exit(2);
    }
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let t_sym = arena.intern_sym("t");
    match args[0].as_str() {
        "rlc" if args.len() == 4 => {
            let r = parse_rat_or_decimal(&args[1], &mut budget).unwrap();
            let l = parse_rat_or_decimal(&args[2], &mut budget).unwrap();
            let c = parse_rat_or_decimal(&args[3], &mut budget).unwrap();
            match classify_rlc(&r, &l, &c, &mut budget) {
                Ok(res) => println!(
                    "damping: {:?}, alpha = {}, omega0^2 = {}, Delta = {}",
                    res.damping, res.alpha, res.omega0_sq, res.discriminant
                ),
                Err(err) => {
                    eprintln!("ODE error: {err}");
                    process::exit(1);
                }
            }
        }
        "rc" if args.len() == 4 => {
            let r = parse_rat_or_decimal(&args[1], &mut budget).unwrap();
            let c = parse_rat_or_decimal(&args[2], &mut budget).unwrap();
            let v0 = parse_rat_or_decimal(&args[3], &mut budget).unwrap();
            match solve_rc_charging(&mut arena, &r, &c, &v0, t_sym, &mut budget) {
                Ok(sol) => println!(
                    "tau = {} s, V(t) = {}, I(t) = {}",
                    sol.tau_s,
                    format_expr(&arena, sol.voltage_expr, FormatKind::Plain),
                    format_expr(&arena, sol.current_expr, FormatKind::Plain)
                ),
                Err(err) => {
                    eprintln!("ODE error: {err}");
                    process::exit(1);
                }
            }
        }
        "sho" if args.len() == 5 => {
            let m = parse_rat_or_decimal(&args[1], &mut budget).unwrap();
            let k = parse_rat_or_decimal(&args[2], &mut budget).unwrap();
            let x0 = parse_rat_or_decimal(&args[3], &mut budget).unwrap();
            let v0 = parse_rat_or_decimal(&args[4], &mut budget).unwrap();
            match solve_harmonic_oscillator(&mut arena, &m, &k, &x0, &v0, t_sym, &mut budget) {
                Ok(sol) => println!(
                    "omega = {}, T = {}, x(t) = {}",
                    format_expr(&arena, sol.omega_expr, FormatKind::Plain),
                    format_expr(&arena, sol.period_expr, FormatKind::Plain),
                    format_expr(&arena, sol.position_expr, FormatKind::Plain)
                ),
                Err(err) => {
                    eprintln!("ODE error: {err}");
                    process::exit(1);
                }
            }
        }
        _ => {
            eprintln!("Invalid ode arguments");
            process::exit(2);
        }
    }
}

fn parse_rat_or_decimal(s: &str, budget: &mut Budget) -> Result<ExactRat, qedx_core::QedxError> {
    if let Some((n_str, d_str)) = s.split_once('/') {
        let num = qedx_core::ExactInt::from_str_radix10(n_str.trim(), budget)?;
        let den = qedx_core::ExactInt::from_str_radix10(d_str.trim(), budget)?;
        ExactRat::new(num, den, budget)
    } else {
        ExactRat::from_decimal_str(s, budget)
    }
}

fn run_expand(args: &[String]) {
    if args.len() != 1 {
        eprintln!("Usage: qedx-cli expand \"<expr>\"");
        process::exit(2);
    }
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let id = parse_expr(&args[0], ParseMode::Lenient, &mut arena, &mut budget).unwrap_or_else(|e| {
        eprintln!("Parse error: {e}");
        process::exit(1);
    });
    match expand_expr(&mut arena, id, &mut budget) {
        Ok(out) => println!("{}", format_expr(&arena, out, FormatKind::Plain)),
        Err(err) => {
            eprintln!("Expand error: {err}");
            process::exit(1);
        }
    }
}

fn run_partial_fractions(args: &[String]) {
    if args.len() < 2 || args.len() > 3 {
        eprintln!("Usage: qedx-cli partial-fractions \"<numer>\" \"<denom>\" [var]");
        process::exit(2);
    }
    let var_name = args.get(2).map_or("x", String::as_str);
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let n_id = parse_expr(&args[0], ParseMode::Lenient, &mut arena, &mut budget).unwrap_or_else(|e| {
        eprintln!("Parse error: {e}");
        process::exit(1);
    });
    let d_id = parse_expr(&args[1], ParseMode::Lenient, &mut arena, &mut budget).unwrap_or_else(|e| {
        eprintln!("Parse error: {e}");
        process::exit(1);
    });
    let sym = arena.intern_sym(var_name);
    let numer = UniPoly::from_expr(&arena, n_id, sym, &mut budget).unwrap().unwrap();
    let denom = UniPoly::from_expr(&arena, d_id, sym, &mut budget).unwrap().unwrap();
    match partial_fractions(&numer, &denom, &mut budget) {
        Ok((quot, terms)) => {
            let mut parts = Vec::new();
            if !quot.is_zero() {
                let q_id = quot.to_expr(&mut arena, sym, &mut budget).unwrap();
                parts.push(format_expr(&arena, q_id, FormatKind::Plain));
            }
            for t in &terms {
                let tn = t.numer.to_expr(&mut arena, sym, &mut budget).unwrap();
                let td = t.denom.to_expr(&mut arena, sym, &mut budget).unwrap();
                let np = format_expr(&arena, tn, FormatKind::Plain);
                let dp = format_expr(&arena, td, FormatKind::Plain);
                if t.power == 1 {
                    parts.push(format!("({np})/({dp})"));
                } else {
                    parts.push(format!("({np})/({dp})^{}", t.power));
                }
            }
            println!("{}", if parts.is_empty() { String::from("0") } else { parts.join(" + ") });
        }
        Err(err) => {
            eprintln!("Partial fractions error: {err}");
            process::exit(1);
        }
    }
}

fn run_matrix(args: &[String]) {
    if args.len() < 2 {
        eprintln!("Usage: qedx-cli matrix rref|det|inv|nullspace|transpose|eig \"<A>\" | matmul \"<A>\" \"<B>\" | linsolve \"<A>\" \"<b>\"");
        process::exit(2);
    }
    let mut budget = Budget::default_native();
    let a = parse_exact_matrix(&args[1], &mut budget).unwrap_or_else(|e| {
        eprintln!("Matrix parse error: {e}");
        process::exit(1);
    });
    match args[0].as_str() {
        "rref" => match a.rref(&mut budget) {
            Ok(res) => println!("rank = {}, rref = {}", res.pivots.len(), format_matrix_plain(&res.matrix)),
            Err(err) => { eprintln!("Matrix error: {err}"); process::exit(1); }
        },
        "det" => match a.det(&mut budget) {
            Ok(d) => println!("{d}"),
            Err(err) => { eprintln!("Matrix error: {err}"); process::exit(1); }
        },
        "inv" => match a.inverse(&mut budget) {
            Ok(Some(inv)) => println!("{}", format_matrix_plain(&inv)),
            Ok(None) => println!("singular"),
            Err(err) => { eprintln!("Matrix error: {err}"); process::exit(1); }
        },
        "transpose" => println!("{}", format_matrix_plain(&a.transpose())),
        "nullspace" => match a.nullspace(&mut budget) {
            Ok(basis) => {
                let s: Vec<String> = basis.iter().map(|v| format_vec_plain(v)).collect();
                println!("dim = {}, basis = [{}]", basis.len(), s.join(", "));
            }
            Err(err) => { eprintln!("Matrix error: {err}"); process::exit(1); }
        },
        "matmul" => {
            if args.len() != 3 {
                eprintln!("Usage: qedx-cli matrix matmul \"<A>\" \"<B>\"");
                process::exit(2);
            }
            let b = parse_exact_matrix(&args[2], &mut budget).unwrap_or_else(|e| {
                eprintln!("Matrix B parse error: {e}");
                process::exit(1);
            });
            match a.matmul(&b, &mut budget) {
                Ok(prod) => println!("{}", format_matrix_plain(&prod)),
                Err(err) => { eprintln!("Matrix error: {err}"); process::exit(1); }
            }
        }
        "linsolve" => {
            if args.len() != 3 {
                eprintln!("Usage: qedx-cli matrix linsolve \"<A>\" \"<b>\"");
                process::exit(2);
            }
            let b = parse_rat_vector(&args[2], &mut budget).unwrap_or_else(|e| {
                eprintln!("Vector b parse error: {e}");
                process::exit(1);
            });
            match solve_linear_system(&a, &b, &mut budget) {
                Ok(LinearSolution::Unique(v)) => println!("unique: {}", format_vec_plain(&v)),
                Ok(LinearSolution::Infinite { particular, basis }) => {
                    let bs: Vec<String> = basis.iter().map(|v| format_vec_plain(v)).collect();
                    println!("infinite: {} + span({})", format_vec_plain(&particular), bs.join(", "));
                }
                Ok(LinearSolution::NoSolution) => println!("no solution"),
                Err(err) => { eprintln!("Matrix error: {err}"); process::exit(1); }
            }
        }
        "eig" => {
            let mut arena = ExprArena::new();
            let cp = a.characteristic_poly(&mut budget).unwrap();
            let lam = arena.intern_sym("lambda");
            let cp_id = cp.to_expr(&mut arena, lam, &mut budget).unwrap();
            println!("char_poly(lambda) = {}", format_expr(&arena, cp_id, FormatKind::Plain));
            match a.eigenvalues(&mut arena, &mut budget) {
                Ok(EquationSolution::Roots(roots)) => {
                    let s: Vec<String> = roots.iter().map(|&r| format_expr(&arena, r, FormatKind::Plain)).collect();
                    println!("eigenvalues = {{{}}}", s.join(", "));
                }
                Ok(EquationSolution::NoRealSolution) => println!("no real eigenvalues"),
                Ok(EquationSolution::AllReals) => println!("all reals"),
                Err(err) => { eprintln!("Eigenvalue error: {err}"); process::exit(1); }
            }
        }
        "lu" => {
            let mf: Vec<Vec<f64>> = (0..a.rows)
                .map(|r| (0..a.cols).map(|c| a.get(r, c).to_f64_approx()).collect())
                .collect();
            match lu_decompose(&mf, &mut budget) {
                Ok(lu) => println!("P = {:?}, det = {:.6}, L = {:?}, U = {:?}", lu.p, lu.det_approx, lu.l, lu.u),
                Err(err) => { eprintln!("LU error: {err}"); process::exit(1); }
            }
        }
        "qr" => {
            let mf: Vec<Vec<f64>> = (0..a.rows)
                .map(|r| (0..a.cols).map(|c| a.get(r, c).to_f64_approx()).collect())
                .collect();
            match qr_decompose(&mf, &mut budget) {
                Ok(qr) => println!("Q = {:?}, R = {:?}", qr.q, qr.r),
                Err(err) => { eprintln!("QR error: {err}"); process::exit(1); }
            }
        }
        "svd" => {
            let mf: Vec<Vec<f64>> = (0..a.rows)
                .map(|r| (0..a.cols).map(|c| a.get(r, c).to_f64_approx()).collect())
                .collect();
            match svd_decompose(&mf, &mut budget) {
                Ok(svd) => println!("S = {:?}, U = {:?}, Vt = {:?}", svd.s, svd.u, svd.vt),
                Err(err) => { eprintln!("SVD error: {err}"); process::exit(1); }
            }
        }
        "lstsq" => {
            let b_raw = args.get(2).unwrap_or_else(|| {
                eprintln!("matrix lstsq requires <b>");
                process::exit(2);
            });
            let b_rats = parse_rat_vector(b_raw, &mut budget).unwrap();
            let bf: Vec<f64> = b_rats.iter().map(ExactRat::to_f64_approx).collect();
            let mf: Vec<Vec<f64>> = (0..a.rows)
                .map(|r| (0..a.cols).map(|c| a.get(r, c).to_f64_approx()).collect())
                .collect();
            match least_squares_qr(&mf, &bf, &mut budget) {
                Ok(ls) => println!("x = {:?}, residual_norm = {:.6}, rank = {}", ls.x, ls.residual_norm, ls.rank),
                Err(err) => { eprintln!("LSTSQ error: {err}"); process::exit(1); }
            }
        }
        other => {
            eprintln!("Unknown matrix op: {other}");
            process::exit(2);
        }
    }
}

fn run_nintegrate(args: &[String]) {
    let (expr_s, var_name, a_s, b_s) = match args {
        [e, a, b] => (e.as_str(), "x", a.as_str(), b.as_str()),
        [e, v, a, b] => (e.as_str(), v.as_str(), a.as_str(), b.as_str()),
        _ => {
            eprintln!("Usage: qedx-cli nintegrate \"<expr>\" [var] <a> <b>");
            process::exit(2);
        }
    };
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let expr = parse_expr(expr_s, ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let var = arena.intern_sym(var_name);
    let a: f64 = a_s.parse().unwrap();
    let b: f64 = b_s.parse().unwrap();
    match nintegrate_simpson(&arena, expr, var, a, b, 1e-7, &mut budget) {
        Ok(val) => println!("{val}"),
        Err(err) => { eprintln!("Numeric integration error: {err}"); process::exit(1); }
    }
}

fn run_nroots(args: &[String]) {
    let (expr_s, var_name, a_s, b_s) = match args {
        [e, a, b] => (e.as_str(), "x", a.as_str(), b.as_str()),
        [e, v, a, b] => (e.as_str(), v.as_str(), a.as_str(), b.as_str()),
        _ => {
            eprintln!("Usage: qedx-cli nroots \"<expr>\" [var] <a> <b>");
            process::exit(2);
        }
    };
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let expr = parse_expr(expr_s, ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let var = arena.intern_sym(var_name);
    let a: f64 = a_s.parse().unwrap();
    let b: f64 = b_s.parse().unwrap();
    match nroots_interval(&arena, expr, var, a, b, 400, &mut budget) {
        Ok(roots) => {
            let s: Vec<String> = roots.iter().map(|r| format!("{r}")).collect();
            println!("{{{}}}", s.join(", "));
        }
        Err(err) => { eprintln!("Numeric roots error: {err}"); process::exit(1); }
    }
}

fn run_numtheory(args: &[String]) {
    if args.len() < 2 {
        eprintln!("Usage: qedx-cli numtheory prime <n> | factor <n> | xgcd <a> <b> | crt \"<a1 mod m1; a2 mod m2>\"");
        process::exit(2);
    }
    let mut budget = Budget::default_native();
    match args[0].as_str() {
        "prime" => {
            let n = ExactInt::from_str_radix10(&args[1], &mut budget).unwrap();
            println!("{}", is_prime(&n, &mut budget).unwrap());
        }
        "factor" => {
            let n = ExactInt::from_str_radix10(&args[1], &mut budget).unwrap();
            let fs = prime_factorize(&n, &mut budget).unwrap();
            let s: Vec<String> = fs
                .iter()
                .map(|(p, e)| if *e == 1 { p.to_string() } else { format!("{p}^{e}") })
                .collect();
            println!("{}", if s.is_empty() { String::from("1") } else { s.join(" * ") });
        }
        "xgcd" if args.len() == 3 => {
            let a = ExactInt::from_str_radix10(&args[1], &mut budget).unwrap();
            let b = ExactInt::from_str_radix10(&args[2], &mut budget).unwrap();
            let eg = extended_gcd(&a, &b, &mut budget).unwrap();
            println!("gcd = {}, x = {}, y = {}", eg.g, eg.x, eg.y);
        }
        "crt" => {
            let mut congs = Vec::new();
            for part in args[1].split([';', ',']).map(str::trim).filter(|s| !s.is_empty()) {
                let (a_s, m_s) = part.split_once("mod").expect("expected 'a mod m'");
                congs.push((
                    ExactInt::from_str_radix10(a_s.trim(), &mut budget).unwrap(),
                    ExactInt::from_str_radix10(m_s.trim(), &mut budget).unwrap(),
                ));
            }
            match solve_crt(&congs, &mut budget).unwrap() {
                Some(sol) => println!("x = {} (mod {})", sol.remainder, sol.modulus),
                None => println!("no solution"),
            }
        }
        _ => {
            eprintln!("Invalid numtheory arguments");
            process::exit(2);
        }
    }
}

fn run_grad(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: qedx-cli grad \"<expr>\" [x,y,...]");
        process::exit(2);
    }
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let expr = parse_expr(&args[0], ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let vars_str = args.get(1).map_or("x,y", String::as_str);
    let syms: Vec<_> = vars_str
        .split(',')
        .map(|s| arena.intern_sym(s.trim()))
        .collect();
    match gradient(&mut arena, expr, &syms, &mut budget) {
        Ok(parts) => {
            let rendered: Vec<String> = parts
                .iter()
                .map(|&p| format_expr(&arena, p, FormatKind::Plain))
                .collect();
            println!("[{}]", rendered.join(", "));
        }
        Err(err) => {
            eprintln!("Grad error: {err}");
            process::exit(1);
        }
    }
}

fn run_sys2(args: &[String]) {
    if args.len() < 2 {
        eprintln!("Usage: qedx-cli sys2 \"<eq1>\" \"<eq2>\" [x] [y]");
        process::exit(2);
    }
    let vx = args.get(2).map_or("x", String::as_str);
    let vy = args.get(3).map_or("y", String::as_str);
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let e1 = parse_expr(&args[0], ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let e2 = parse_expr(&args[1], ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let sx = arena.intern_sym(vx);
    let sy = arena.intern_sym(vy);
    match solve_system_2x2(&mut arena, e1, e2, sx, sy, &mut budget) {
        Ok(pairs) => {
            let rendered: Vec<String> = pairs
                .iter()
                .map(|&(px, py)| {
                    format!(
                        "({}, {})",
                        format_expr(&arena, px, FormatKind::Plain),
                        format_expr(&arena, py, FormatKind::Plain)
                    )
                })
                .collect();
            println!("{}", rendered.join(", "));
        }
        Err(err) => {
            eprintln!("System solve error: {err}");
            process::exit(1);
        }
    }
}

fn run_ode2(args: &[String]) {
    if args.len() < 5 {
        eprintln!("Usage: qedx-cli ode2 <a> <b> <c> <y0> <dy0> [--const <k> | --exp <k,rate>]");
        process::exit(2);
    }
    let mut budget = Budget::default_native();
    let a = parse_rat_or_decimal(&args[0], &mut budget).unwrap();
    let b = parse_rat_or_decimal(&args[1], &mut budget).unwrap();
    let c = parse_rat_or_decimal(&args[2], &mut budget).unwrap();
    let y0 = parse_rat_or_decimal(&args[3], &mut budget).unwrap();
    let dy0 = parse_rat_or_decimal(&args[4], &mut budget).unwrap();
    let forcing = match args.get(5).map(String::as_str) {
        Some("--const") => OdeForcing::Constant(
            parse_rat_or_decimal(args.get(6).expect("--const requires k"), &mut budget).unwrap(),
        ),
        Some("--exp") => {
            let arg = args.get(6).expect("--exp requires k,rate");
            let (ks, rs) = arg.split_once(',').expect("expected k,rate");
            OdeForcing::Exp {
                coeff: parse_rat_or_decimal(ks.trim(), &mut budget).unwrap(),
                rate: parse_rat_or_decimal(rs.trim(), &mut budget).unwrap(),
            }
        }
        _ => OdeForcing::Zero,
    };
    let mut arena = ExprArena::new();
    let t_sym = arena.intern_sym("t");
    match solve_ode2_const_coeff(&mut arena, &a, &b, &c, &y0, &dy0, t_sym, &forcing, &mut budget) {
        Ok(sol) => {
            println!("regime = {}", sol.regime);
            for st in &sol.steps {
                println!("  {st}");
            }
            println!("y(t) = {}", format_expr(&arena, sol.y_expr, FormatKind::Plain));
        }
        Err(err) => {
            eprintln!("ODE2 error: {err}");
            process::exit(1);
        }
    }
}

fn run_smiles(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: qedx-cli smiles \"<SMILES>\"");
        process::exit(2);
    }
    let mut budget = Budget::default_native();
    match parse_smiles_formula(&args[0], &mut budget) {
        Ok(a) => println!(
            "formula = {}, mass = {} (~{:.4}) g/mol, rings = {}, IHD = {}",
            a.hill_formula,
            a.molar_mass_g_mol,
            a.molar_mass_g_mol.to_f64_approx(),
            a.ring_count,
            a.ihd
        ),
        Err(err) => {
            eprintln!("SMILES error: {err}");
            process::exit(1);
        }
    }
}

fn run_faraday(args: &[String]) {
    if args.len() != 4 {
        eprintln!("Usage: qedx-cli faraday <I_A> <t_s> <n_e> <M_g_mol>");
        process::exit(2);
    }
    let cur: f64 = args[0].parse().unwrap();
    let t: f64 = args[1].parse().unwrap();
    let n: u32 = args[2].parse().unwrap();
    let m: f64 = args[3].parse().unwrap();
    match faraday_electrolysis(cur, t, n, m) {
        Ok(r) => println!(
            "Q = {:.2} C, mol_e = {:.5}, mol_dep = {:.5}, mass = {:.4} g",
            r.charge_c, r.moles_e, r.moles_deposited, r.mass_deposited_g
        ),
        Err(err) => {
            eprintln!("Faraday error: {err}");
            process::exit(1);
        }
    }
}

fn run_relativity(args: &[String]) {
    if args.len() != 2 {
        eprintln!("Usage: qedx-cli relativity <mass_kg> <beta>");
        process::exit(2);
    }
    let m: f64 = args[0].parse().unwrap();
    let beta: f64 = args[1].parse().unwrap();
    match relativistic_kinematics(m, beta) {
        Ok(r) => println!(
            "gamma = {:.6}, E0 = {:.6e} J, E = {:.6e} J, K = {:.6e} J, p = {:.6e} kg*m/s",
            r.gamma, r.rest_energy_j, r.total_energy_j, r.kinetic_energy_j, r.momentum_kg_ms
        ),
        Err(err) => {
            eprintln!("Relativity error: {err}");
            process::exit(1);
        }
    }
}

fn run_bohr(args: &[String]) {
    if args.len() != 2 {
        eprintln!("Usage: qedx-cli bohr <n_init> <n_final>");
        process::exit(2);
    }
    let n1: u32 = args[0].parse().unwrap();
    let n2: u32 = args[1].parse().unwrap();
    match bohr_hydrogen_transition(n1, n2) {
        Ok(b) => println!(
            "{} dE = {:.4} eV, lambda = {:.2} nm",
            if b.is_emission { "emission" } else { "absorption" },
            b.delta_e_ev,
            b.wavelength_nm
        ),
        Err(err) => {
            eprintln!("Bohr error: {err}");
            process::exit(1);
        }
    }
}

fn run_lu_direct(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: qedx-cli lu \"<matrix>\"");
        process::exit(2);
    }
    let mut forwarded = Vec::with_capacity(args.len() + 1);
    forwarded.push(String::from("lu"));
    forwarded.extend(args.iter().cloned());
    run_matrix(&forwarded);
}

fn run_qr_direct(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: qedx-cli qr \"<matrix>\"");
        process::exit(2);
    }
    let mut forwarded = Vec::with_capacity(args.len() + 1);
    forwarded.push(String::from("qr"));
    forwarded.extend(args.iter().cloned());
    run_matrix(&forwarded);
}

fn run_fft(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: qedx-cli fft \"<v1,v2,...>\"");
        process::exit(2);
    }
    let raw = args[0].trim().trim_start_matches('[').trim_end_matches(']');
    let toks: Vec<&str> = if raw.contains(',') || raw.contains(';') {
        raw.split([',', ';']).map(str::trim).filter(|s| !s.is_empty()).collect()
    } else {
        raw.split_whitespace().collect()
    };
    let mut samples = Vec::with_capacity(toks.len());
    for t in toks {
        let val: f64 = t.parse().unwrap_or_else(|_| {
            eprintln!("Invalid float in fft input: {t}");
            process::exit(2);
        });
        samples.push(val);
    }
    let mut budget = Budget::default_native();
    match fft_1d(&samples, &mut budget) {
        Ok(bins) => {
            for b in bins {
                println!(
                    "k={}: ({:.4}, {:.4}) |X|={:.4} phase={:.4} rad",
                    b.index, b.re, b.im, b.magnitude, b.phase_rad
                );
            }
        }
        Err(err) => {
            eprintln!("FFT error: {err}");
            process::exit(1);
        }
    }
}

fn run_factorial(args: &[String]) {
    if args.len() != 1 {
        eprintln!("Usage: qedx-cli factorial <n>");
        process::exit(2);
    }
    let n: u32 = args[0].parse().unwrap_or_else(|_| {
        eprintln!("factorial requires a non-negative integer");
        process::exit(2);
    });
    let mut budget = Budget::default_native();
    match factorial(n, &mut budget) {
        Ok(v) => println!("{v}"),
        Err(err) => {
            eprintln!("Factorial error: {err}");
            process::exit(1);
        }
    }
}

fn run_comb(args: &[String]) {
    if args.len() != 2 {
        eprintln!("Usage: qedx-cli comb <n> <k>");
        process::exit(2);
    }
    let n: u32 = args[0].parse().unwrap_or_else(|_| process::exit(2));
    let k: u32 = args[1].parse().unwrap_or_else(|_| process::exit(2));
    let mut budget = Budget::default_native();
    match combinations(n, k, &mut budget) {
        Ok(v) => println!("{v}"),
        Err(err) => {
            eprintln!("Comb error: {err}");
            process::exit(1);
        }
    }
}

fn run_perm(args: &[String]) {
    if args.len() != 2 {
        eprintln!("Usage: qedx-cli perm <n> <k>");
        process::exit(2);
    }
    let n: u32 = args[0].parse().unwrap_or_else(|_| process::exit(2));
    let k: u32 = args[1].parse().unwrap_or_else(|_| process::exit(2));
    let mut budget = Budget::default_native();
    match permutations(n, k, &mut budget) {
        Ok(v) => println!("{v}"),
        Err(err) => {
            eprintln!("Perm error: {err}");
            process::exit(1);
        }
    }
}

fn run_catalan(args: &[String]) {
    if args.len() != 1 {
        eprintln!("Usage: qedx-cli catalan <n>");
        process::exit(2);
    }
    let n: u32 = args[0].parse().unwrap_or_else(|_| process::exit(2));
    let mut budget = Budget::default_native();
    match catalan(n, &mut budget) {
        Ok(v) => println!("{v}"),
        Err(err) => {
            eprintln!("Catalan error: {err}");
            process::exit(1);
        }
    }
}

fn run_sum_prod(args: &[String], is_prod: bool) {
    let name = if is_prod { "prod" } else { "sum" };
    if args.len() != 4 {
        eprintln!("Usage: qedx-cli {name} \"<expr>\" <var> <lo> <hi>");
        process::exit(2);
    }
    let lo: i64 = args[2].parse().unwrap_or_else(|_| process::exit(2));
    let hi: i64 = args[3].parse().unwrap_or_else(|_| process::exit(2));
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let body = parse_expr(&args[0], ParseMode::Lenient, &mut arena, &mut budget)
        .unwrap_or_else(|err| {
            eprintln!("Parse error: {err}");
            process::exit(1);
        });
    let var = arena.intern_sym(&args[1]);
    let mut acc = arena.int(if is_prod { 1 } else { 0 }, &mut budget).unwrap();
    if lo <= hi {
        for k in lo..=hi {
            let k_val = arena.int(k, &mut budget).unwrap();
            let inst = substitute(&mut arena, body, var, k_val, &mut budget).unwrap();
            let inst_s = simplify_identities(&mut arena, inst, &mut budget)
                .unwrap()
                .final_expr;
            let raw = if is_prod {
                arena.mul(vec![acc, inst_s], &mut budget).unwrap()
            } else {
                arena.add(vec![acc, inst_s], &mut budget).unwrap()
            };
            acc = simplify(&mut arena, raw, &mut budget).unwrap().final_expr;
        }
    }
    println!("{}", format_expr(&arena, acc, FormatKind::Plain));
}

fn parse_cli_floats(raw: &str) -> Vec<f64> {
    let clean = raw.trim().trim_start_matches('[').trim_end_matches(']');
    let toks: Vec<&str> = if clean.contains(',') || clean.contains(';') {
        clean.split([',', ';']).map(str::trim).filter(|s| !s.is_empty()).collect()
    } else {
        clean.split_whitespace().collect()
    };
    toks.into_iter()
        .map(|t| {
            t.parse::<f64>().unwrap_or_else(|_| {
                eprintln!("Invalid float '{t}'");
                process::exit(2);
            })
        })
        .collect()
}

fn run_stats(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: qedx-cli stats \"<v1, v2, ...>\"");
        process::exit(2);
    }
    let vals = parse_cli_floats(&args[0]);
    match summarize(&vals) {
        Ok(s) => println!(
            "count={}, mean={:.6}, median={:.6}, q1={:.6}, q3={:.6}, std_sample={:.6}, var_sample={:.6}, min={:.6}, max={:.6}",
            s.count, s.mean, s.median, s.q1, s.q3, s.std_sample, s.variance_sample, s.min, s.max
        ),
        Err(err) => {
            eprintln!("Stats error: {err}");
            process::exit(1);
        }
    }
}

fn run_linreg(args: &[String]) {
    if args.len() != 2 {
        eprintln!("Usage: qedx-cli linreg \"<x1, x2, ...>\" \"<y1, y2, ...>\"");
        process::exit(2);
    }
    let xs = parse_cli_floats(&args[0]);
    let ys = parse_cli_floats(&args[1]);
    match linear_regression(&xs, &ys) {
        Ok(lr) => println!(
            "slope={:.6}, intercept={:.6}, r={:.6}, R^2={:.6}, rmse={:.6}",
            lr.slope, lr.intercept, lr.r, lr.r_squared, lr.rmse
        ),
        Err(err) => {
            eprintln!("Linreg error: {err}");
            process::exit(1);
        }
    }
}

fn run_critical2d(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: qedx-cli critical2d \"<expr>\" [x] [y]");
        process::exit(2);
    }
    let x_name = args.get(1).map_or("x", String::as_str);
    let y_name = args.get(2).map_or("y", String::as_str);
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let expr = parse_expr(&args[0], ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let vx = arena.intern_sym(x_name);
    let vy = arena.intern_sym(y_name);
    match classify_critical_2d(&mut arena, expr, vx, vy, &mut budget) {
        Ok(pts) => {
            for cp in pts {
                let kind_s = match cp.kind {
                    CriticalPointKind::LocalMin => "local_min",
                    CriticalPointKind::LocalMax => "local_max",
                    CriticalPointKind::Saddle => "saddle",
                    CriticalPointKind::Degenerate => "degenerate",
                };
                println!(
                    "({}, {}) -> {kind_s} (f={}, det={})",
                    format_expr(&arena, cp.x, FormatKind::Plain),
                    format_expr(&arena, cp.y, FormatKind::Plain),
                    format_expr(&arena, cp.f_val, FormatKind::Plain),
                    format_expr(&arena, cp.hessian_det, FormatKind::Plain)
                );
            }
        }
        Err(err) => {
            eprintln!("Critical2D error: {err}");
            process::exit(1);
        }
    }
}

fn run_tcb(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: qedx-cli tcb poly \"<lhs>\" \"<rhs>\" | tcb antideriv \"<integrand>\" <var> \"<claimed>\"");
        process::exit(2);
    }
    match args[0].as_str() {
        "poly" if args.len() == 3 => match check_poly_identity_str(&args[1], &args[2]) {
            Ok(rc) => println!("VALID ({}, {} step)", rc.kind, rc.steps_checked),
            Err(e) => {
                eprintln!("REJECTED: {e}");
                process::exit(1);
            }
        },
        "antideriv" if args.len() == 4 => {
            match check_antiderivative_str(&args[1], &args[2], &args[3]) {
                Ok(rc) => println!("VALID ({})", rc.kind),
                Err(e) => {
                    eprintln!("REJECTED: {e}");
                    process::exit(1);
                }
            }
        }
        _ => {
            eprintln!("Invalid tcb arguments");
            process::exit(2);
        }
    }
}

fn run_ball(args: &[String]) {
    if args.len() != 1 {
        eprintln!("Usage: qedx-cli ball \"<expr>\"");
        process::exit(2);
    }
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let expr = parse_expr(&args[0], ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    match eval_expr_ball(&arena, expr, &[], &mut budget) {
        Ok(b) => println!("{} (contains_zero={})", b.format_pm(), b.contains_zero()),
        Err(e) => {
            eprintln!("Ball64 error: {e}");
            process::exit(1);
        }
    }
}

fn run_laplace(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: qedx-cli laplace \"<expr>\" [t] [s]");
        process::exit(2);
    }
    let t_name = args.get(1).map_or("t", String::as_str);
    let s_name = args.get(2).map_or("s", String::as_str);
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let expr = parse_expr(&args[0], ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let st = arena.intern_sym(t_name);
    let ss = arena.intern_sym(s_name);
    match laplace_transform(&mut arena, expr, st, ss, &mut budget) {
        Ok(res) => println!("{}", format_expr(&arena, res, FormatKind::Plain)),
        Err(e) => {
            eprintln!("Laplace error: {e}");
            process::exit(1);
        }
    }
}

fn run_residue(args: &[String]) {
    if args.len() != 3 {
        eprintln!("Usage: qedx-cli residue \"<expr>\" <z> <z0>");
        process::exit(2);
    }
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let expr = parse_expr(&args[0], ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let sz = arena.intern_sym(&args[1]);
    let z0 = parse_expr(&args[2], ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    match residue_at_pole(&mut arena, expr, sz, z0, &mut budget) {
        Ok(res) => println!("{}", format_expr(&arena, res, FormatKind::Plain)),
        Err(e) => {
            eprintln!("Residue error: {e}");
            process::exit(1);
        }
    }
}

fn run_euler_lagrange(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: qedx-cli euler-lagrange \"<L>\" [q] [dq]");
        process::exit(2);
    }
    let q_name = args.get(1).map_or("q", String::as_str);
    let dq_name = args.get(2).map_or("dq", String::as_str);
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let lag = parse_expr(&args[0], ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let sq = arena.intern_sym(q_name);
    let sdq = arena.intern_sym(dq_name);
    let sddq = arena.intern_sym("ddq");
    let st = arena.intern_sym("t");
    match euler_lagrange(&mut arena, lag, sq, sdq, sddq, st, &mut budget) {
        Ok(res) => println!("{} = 0", format_expr(&arena, res, FormatKind::Plain)),
        Err(e) => {
            eprintln!("Euler-Lagrange error: {e}");
            process::exit(1);
        }
    }
}

fn run_huckel(args: &[String]) {
    if args.len() != 2 {
        eprintln!("Usage: qedx-cli huckel <linear|cyclic> <n>");
        process::exit(2);
    }
    let cyclic = args[0].eq_ignore_ascii_case("cyclic");
    let n: usize = args[1].parse().unwrap_or_else(|_| process::exit(2));
    match huckel_mo(n, cyclic) {
        Ok(r) => println!(
            "E_pi={:.4} beta, deloc={:.4} beta, {}",
            r.total_pi_beta, r.deloc_energy_beta, r.aromatic_class
        ),
        Err(e) => {
            eprintln!("Huckel error: {e}");
            process::exit(1);
        }
    }
}
