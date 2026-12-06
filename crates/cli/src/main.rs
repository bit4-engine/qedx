#![warn(clippy::all)]

use std::env;
use std::process;

use qedx_chem::{balance_reaction, gibbs_free_energy, ph_weak_acid};
use qedx_core::{
    Bound, Budget, EquationSolution, ExactRat, ExprArena, ExprNode, InequalityProof, LimitPoint,
    LimitValue, PropProofResult, QuadMethod, RelOp, UniPoly, Verbosity, diff, integrate, limit,
    parse_prop, prove_poly_nonneg, prove_prop, prove_sum_induction, simplify_identities,
    solve_equation, solve_inequality, taylor_series, verify_graph,
};
use qedx_gen::{DifficultyVec, Domain, GenConfig, generate_batch};
use qedx_parse::{FormatKind, ParseMode, format_expr, format_step_graph, parse_expr};
use qedx_phys::{
    PhysVar, classify_rlc, parse_dim_name, prove_dimensional_consistency,
    solve_harmonic_oscillator, solve_physics, solve_rc_charging,
};
use qedx_units::{DimVec, Unit, convert_rat, lookup_unit};
use qedx_verify::{QtyTolerance, is_equiv_qty_str, is_equiv_str, score_math_steps};
use qedx_wasm::TirSession;

fn print_usage() {
    eprintln!(
        "qedx-cli v0.3\n\
         Usage:\n\
         \tqedx-cli eval \"<expr>\" [--mode strict|lenient] [--verbosity compact|standard|pedagogic] [--format plain|latex|json|chatml]\n\
         \tqedx-cli convert <value> <from_unit> <to_unit>\n\
         \tqedx-cli solve \"<eq_or_ineq>\" [var] [--method formula|factor|square]\n\
         \tqedx-cli factor \"<poly>\" [var]\n\
         \tqedx-cli diff \"<expr>\" [var]\n\
         \tqedx-cli integrate \"<expr>\" [var]\n\
         \tqedx-cli limit \"<expr>\" <var> <point>\n\
         \tqedx-cli taylor \"<expr>\" <var> <center> <order>\n\
         \tqedx-cli prove prop \"<premises> |- <goal>\" | sos \"<poly>\" | induction \"<f(k)>\" \"<F(n)>\"\n\
         \tqedx-cli balance \"<reaction>\"\n\
         \tqedx-cli chem-eq ph-weak <C> <Ka> | gibbs <dH_kJ> <dS_J_K> <T_K>\n\
         \tqedx-cli phys <target> --given \"m=2 kg,F=10 N,dx=10 m,v0=0 m/s\" [--all-paths]\n\
         \tqedx-cli ode rlc <R> <L> <C> | rc <R> <C> <V0> | sho <m> <k> <x0> <v0>\n\
         \tqedx-cli dimcheck \"<lhs = rhs>\" --dims \"F=force,m=mass,a=accel\"\n\
         \tqedx-cli equiv \"<lhs>\" \"<rhs>\" [--qty] [--rel-tol <f64>]\n\
         \tqedx-cli prm \"<step1> || <step2> || ...\"\n\
         \tqedx-cli gen --count <N> [--seed <u64>] [--domain math|phys|chem|mixed] [--format chatml|jsonl]\n\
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
        "phys" => run_phys(&args[2..]),
        "dimcheck" => run_dimcheck(&args[2..]),
        "equiv" => run_equiv(&args[2..]),
        "prm" => run_prm(&args[2..]),
        "gen" => run_gen(&args[2..]),
        "tir" => run_tir(&args[2..]),
        "factor" => run_factor(&args[2..]),
        "prove" => run_prove(&args[2..]),
        "chem-eq" => run_chem_eq(&args[2..]),
        "diff" => run_diff(&args[2..]),
        "integrate" => run_integrate(&args[2..]),
        "limit" => run_limit(&args[2..]),
        "taylor" => run_taylor(&args[2..]),
        "ode" => run_ode(&args[2..]),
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

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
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
        match solve_equation(&mut arena, lhs, rhs, sym, method, &mut budget) {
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
        eprintln!("Usage: qedx-cli prm \"<step1> || <step2> || ...\"");
        process::exit(2);
    }
    let joined = args.join(" ");
    let steps: Vec<&str> = joined
        .split("||")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let mut budget = Budget::default_native();
    let report = score_math_steps(&steps, &mut budget);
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
    let mut domain = Domain::Mixed;
    let mut jsonl = false;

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
                match args.get(i).map(String::as_str) {
                    Some("chatml") => jsonl = false,
                    Some("jsonl") => jsonl = true,
                    _ => {
                        eprintln!("--format must be chatml or jsonl");
                        process::exit(2);
                    }
                }
            }
            other => {
                eprintln!("Unknown option: {other}");
                process::exit(2);
            }
        }
        i += 1;
    }

    let cfg = GenConfig {
        seed,
        shard_id: 0,
        count,
        domain,
        difficulty: DifficultyVec::default(),
    };
    let batch = generate_batch(&cfg);
    for sample in batch {
        if jsonl {
            println!("{}", sample.to_jsonl());
        } else {
            println!("--- #{} [{} / {}] ---", sample.id, sample.domain, sample.style);
            println!("{}", sample.to_chatml());
        }
    }
}

fn run_tir(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: qedx-cli tir \"<cmd1>; <cmd2>\"");
        process::exit(2);
    }
    let script = args.join(" ");
    let mut session = TirSession::new();
    for cmd in script.split(';').map(str::trim).filter(|s| !s.is_empty()) {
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
        "inf" | "+inf" => LimitPoint::PosInf,
        "-inf" => LimitPoint::NegInf,
        s => LimitPoint::Finite(parse_rat_or_decimal(s, &mut budget).unwrap()),
    };
    match limit(&mut arena, expr, var, pt, &mut budget) {
        Ok(LimitValue::Finite(id)) => println!("{}", format_expr(&arena, id, FormatKind::Plain)),
        Ok(LimitValue::PosInf) => println!("+inf"),
        Ok(LimitValue::NegInf) => println!("-inf"),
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
