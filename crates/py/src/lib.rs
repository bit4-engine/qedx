#![warn(clippy::all)]

//! Python C-ABI bridge (`qedx-py`, v0.1c) for `sft_rlvr_6l.py` and STEM RLVR training loops.

pub mod api;

use std::ffi::{CStr, CString, c_char};
use std::panic::catch_unwind;

pub use qedx_core::Budget;

unsafe fn cstr_to_str<'a>(ptr: *const c_char) -> Option<&'a str> {
    if ptr.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(ptr) }.to_str().ok()
}

fn into_c_ptr(s: String) -> *mut c_char {
    match CString::new(s) {
        Ok(cs) => cs.into_raw(),
        Err(_) => CString::new("ERR:nul_byte_in_output")
            .expect("static string has no nul")
            .into_raw(),
    }
}

/// # Safety
/// `lhs` and `rhs` must be valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_is_equiv(lhs: *const c_char, rhs: *const c_char) -> i32 {
    catch_unwind(|| {
        let Some(a) = (unsafe { cstr_to_str(lhs) }) else {
            return -1;
        };
        let Some(b) = (unsafe { cstr_to_str(rhs) }) else {
            return -1;
        };
        i32::from(api::is_equiv(a, b))
    })
    .unwrap_or(-1)
}

/// # Safety
/// `lhs` and `rhs` must be valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_is_equiv_seeded(
    lhs: *const c_char,
    rhs: *const c_char,
    seed: u64,
) -> i32 {
    catch_unwind(|| {
        let Some(a) = (unsafe { cstr_to_str(lhs) }) else {
            return -1;
        };
        let Some(b) = (unsafe { cstr_to_str(rhs) }) else {
            return -1;
        };
        i32::from(api::is_equiv_seeded(a, b, seed))
    })
    .unwrap_or(-1)
}

/// # Safety
/// `lhs` and `rhs` must be valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_is_equiv_qty(
    lhs: *const c_char,
    rhs: *const c_char,
    rel_tol: f64,
    abs_tol: f64,
    check_sig_figs: i32,
) -> i32 {
    catch_unwind(|| {
        let Some(a) = (unsafe { cstr_to_str(lhs) }) else {
            return -1;
        };
        let Some(b) = (unsafe { cstr_to_str(rhs) }) else {
            return -1;
        };
        i32::from(api::is_equiv_qty(
            a,
            b,
            rel_tol,
            abs_tol,
            check_sig_figs != 0,
        ))
    })
    .unwrap_or(-1)
}

/// # Safety
/// `steps_joined` must be a valid NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_score_prm_json(steps_joined: *const c_char) -> *mut c_char {
    catch_unwind(|| {
        let Some(raw) = (unsafe { cstr_to_str(steps_joined) }) else {
            return into_c_ptr(String::from("{\"error\":\"invalid_utf8_or_null\"}"));
        };
        let steps: Vec<&str> = raw.split("||").map(str::trim).filter(|s| !s.is_empty()).collect();
        into_c_ptr(api::score_prm_json(&steps))
    })
    .unwrap_or_else(|_| into_c_ptr(String::from("{\"error\":\"panic\"}")))
}

/// # Safety
/// `steps_joined` must be a valid NUL-terminated UTF-8 C string (`problem` and `reference` may be NULL or empty).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_score_prm_grounded_json(
    steps_joined: *const c_char,
    problem: *const c_char,
    reference: *const c_char,
) -> *mut c_char {
    catch_unwind(|| {
        let Some(raw) = (unsafe { cstr_to_str(steps_joined) }) else {
            return into_c_ptr(String::from("{\"error\":\"invalid_utf8_or_null\"}"));
        };
        let steps: Vec<&str> = raw.split("||").map(str::trim).filter(|s| !s.is_empty()).collect();
        let prob = unsafe { cstr_to_str(problem) }.filter(|s| !s.trim().is_empty());
        let ref_s = unsafe { cstr_to_str(reference) }.filter(|s| !s.trim().is_empty());
        into_c_ptr(api::score_prm_grounded_json(&steps, prob, ref_s))
    })
    .unwrap_or_else(|_| into_c_ptr(String::from("{\"error\":\"panic\"}")))
}

/// # Safety
/// `rxn` must be a valid NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_balance_reaction(rxn: *const c_char) -> *mut c_char {
    catch_unwind(|| {
        let Some(raw) = (unsafe { cstr_to_str(rxn) }) else {
            return into_c_ptr(String::from("ERR:invalid_utf8_or_null"));
        };
        match api::balance_reaction_str(raw) {
            Ok(s) => into_c_ptr(s),
            Err(e) => into_c_ptr(format!("ERR:{e}")),
        }
    })
    .unwrap_or_else(|_| into_c_ptr(String::from("ERR:panic")))
}

/// # Safety
/// `domain` must be NULL or a valid NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_generate_jsonl(
    seed: u64,
    shard_id: u32,
    count: usize,
    domain: *const c_char,
) -> *mut c_char {
    catch_unwind(|| {
        let dom = unsafe { cstr_to_str(domain) }.unwrap_or("mixed");
        into_c_ptr(api::generate_jsonl(seed, shard_id, count, dom))
    })
    .unwrap_or_else(|_| into_c_ptr(String::new()))
}

/// # Safety
/// `domain`, `curriculum`, and `trace_mode` must be NULL or valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_generate_jsonl_with(
    seed: u64,
    shard_id: u32,
    count: usize,
    domain: *const c_char,
    curriculum: *const c_char,
    trace_mode: *const c_char,
) -> *mut c_char {
    catch_unwind(|| {
        let dom = unsafe { cstr_to_str(domain) }.unwrap_or("mixed");
        let cur = unsafe { cstr_to_str(curriculum) }.unwrap_or("balanced");
        let tm = unsafe { cstr_to_str(trace_mode) }.unwrap_or("pure_cot");
        into_c_ptr(api::generate_jsonl_with(seed, shard_id, count, dom, cur, tm))
    })
    .unwrap_or_else(|_| into_c_ptr(String::new()))
}

/// # Safety
/// `domain`, `curriculum`, `trace_mode`, and `families_csv` must be NULL or valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_generate_jsonl_filtered(
    seed: u64,
    shard_id: u32,
    count: usize,
    domain: *const c_char,
    curriculum: *const c_char,
    trace_mode: *const c_char,
    families_csv: *const c_char,
) -> *mut c_char {
    catch_unwind(|| {
        let dom = unsafe { cstr_to_str(domain) }.unwrap_or("mixed");
        let cur = unsafe { cstr_to_str(curriculum) }.unwrap_or("balanced");
        let tm = unsafe { cstr_to_str(trace_mode) }.unwrap_or("pure_cot");
        let fams = unsafe { cstr_to_str(families_csv) }.unwrap_or("");
        into_c_ptr(api::generate_jsonl_filtered(
            seed, shard_id, count, dom, cur, tm, fams,
        ))
    })
    .unwrap_or_else(|_| into_c_ptr(String::new()))
}

/// # Safety
/// `failed_rules_csv` and `failed_domains_csv` must be NULL or valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_mine_hard_jsonl(
    seed: u64,
    shard_id: u32,
    count: usize,
    failed_rules_csv: *const c_char,
    failed_domains_csv: *const c_char,
) -> *mut c_char {
    catch_unwind(|| {
        let rules = unsafe { cstr_to_str(failed_rules_csv) }.unwrap_or("");
        let doms = unsafe { cstr_to_str(failed_domains_csv) }.unwrap_or("");
        into_c_ptr(api::mine_hard_jsonl(seed, shard_id, count, rules, doms))
    })
    .unwrap_or_else(|_| into_c_ptr(String::new()))
}

/// # Safety
/// All C string pointers must be NULL or valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_mine_hard_jsonl_with(
    seed: u64,
    shard_id: u32,
    count: usize,
    failed_rules_csv: *const c_char,
    failed_domains_csv: *const c_char,
    curriculum: *const c_char,
    trace_mode: *const c_char,
) -> *mut c_char {
    catch_unwind(|| {
        let rules = unsafe { cstr_to_str(failed_rules_csv) }.unwrap_or("");
        let doms = unsafe { cstr_to_str(failed_domains_csv) }.unwrap_or("");
        let prof = unsafe { cstr_to_str(curriculum) }.unwrap_or("balanced");
        let tm = unsafe { cstr_to_str(trace_mode) }.unwrap_or("pure_cot");
        into_c_ptr(api::mine_hard_jsonl_with(
            seed, shard_id, count, rules, doms, prof, tm,
        ))
    })
    .unwrap_or_else(|_| into_c_ptr(String::new()))
}

/// # Safety
/// All C string pointers must be NULL or valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_mine_hard_jsonl_filtered(
    seed: u64,
    shard_id: u32,
    count: usize,
    failed_rules_csv: *const c_char,
    failed_domains_csv: *const c_char,
    curriculum: *const c_char,
    trace_mode: *const c_char,
    families_csv: *const c_char,
) -> *mut c_char {
    catch_unwind(|| {
        let rules = unsafe { cstr_to_str(failed_rules_csv) }.unwrap_or("");
        let doms = unsafe { cstr_to_str(failed_domains_csv) }.unwrap_or("");
        let prof = unsafe { cstr_to_str(curriculum) }.unwrap_or("balanced");
        let tm = unsafe { cstr_to_str(trace_mode) }.unwrap_or("pure_cot");
        let fams = unsafe { cstr_to_str(families_csv) }.unwrap_or("");
        into_c_ptr(api::mine_hard_jsonl_filtered(
            seed, shard_id, count, rules, doms, prof, tm, fams,
        ))
    })
    .unwrap_or_else(|_| into_c_ptr(String::new()))
}

/// # Safety
/// `cmd` must be a valid NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_tir_exec(cmd: *const c_char) -> *mut c_char {
    catch_unwind(|| {
        let Some(raw) = (unsafe { cstr_to_str(cmd) }) else {
            return into_c_ptr(String::from("<err code=\"InvalidUtf8\">invalid input</err>"));
        };
        into_c_ptr(api::tir_exec(raw))
    })
    .unwrap_or_else(|_| into_c_ptr(String::from("<err code=\"Panic\">panic</err>")))
}

/// # Safety
/// `expr` and `var` must be valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_diff(expr: *const c_char, var: *const c_char) -> *mut c_char {
    catch_unwind(|| {
        let Some(e) = (unsafe { cstr_to_str(expr) }) else {
            return into_c_ptr(String::from("ERR:invalid_utf8_or_null"));
        };
        let v = unsafe { cstr_to_str(var) }.unwrap_or("x");
        match api::diff_str(e, v) {
            Ok(s) => into_c_ptr(s),
            Err(err) => into_c_ptr(format!("ERR:{err}")),
        }
    })
    .unwrap_or_else(|_| into_c_ptr(String::from("ERR:panic")))
}

/// # Safety
/// `expr` and `vars_csv` must be valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_grad(expr: *const c_char, vars_csv: *const c_char) -> *mut c_char {
    catch_unwind(|| {
        let Some(e) = (unsafe { cstr_to_str(expr) }) else {
            return into_c_ptr(String::from("ERR:invalid_utf8_or_null"));
        };
        let v = unsafe { cstr_to_str(vars_csv) }.unwrap_or("x,y");
        match api::grad_str(e, v) {
            Ok(s) => into_c_ptr(s),
            Err(err) => into_c_ptr(format!("ERR:{err}")),
        }
    })
    .unwrap_or_else(|_| into_c_ptr(String::from("ERR:panic")))
}

/// # Safety
/// All string pointer arguments must be NULL or valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_generate_stream_json(
    out_dir: *const c_char,
    seed: u64,
    start_shard_id: u32,
    target_tokens: u64,
    shard_tokens: u64,
    domain: *const c_char,
    format: *const c_char,
    trace_mode: *const c_char,
    curriculum: *const c_char,
    compress: *const c_char,
) -> *mut c_char {
    catch_unwind(|| {
        let Some(dir) = (unsafe { cstr_to_str(out_dir) }) else {
            return into_c_ptr(String::from("{\"error\":\"out_dir is required\"}"));
        };
        let dom = unsafe { cstr_to_str(domain) }.unwrap_or("mixed");
        let fmt = unsafe { cstr_to_str(format) }.unwrap_or("textbook");
        let tmode = unsafe { cstr_to_str(trace_mode) }.unwrap_or("pure_cot");
        let prof = unsafe { cstr_to_str(curriculum) }.unwrap_or("balanced");
        let comp = unsafe { cstr_to_str(compress) }.unwrap_or("zstd");
        match api::generate_stream_json(
            dir,
            seed,
            start_shard_id,
            target_tokens,
            shard_tokens,
            dom,
            fmt,
            tmode,
            prof,
            comp,
        ) {
            Ok(j) => into_c_ptr(j),
            Err(e) => into_c_ptr(format!("{{\"error\":\"{}\"}}", e.replace('"', "\\\""))),
        }
    })
    .unwrap_or_else(|_| into_c_ptr(String::from("{\"error\":\"panic\"}")))
}

/// # Safety
/// String pointer arguments must be NULL or valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_filter_dataset_json(
    input_path: *const c_char,
    out_pass: *const c_char,
    out_reject: *const c_char,
    min_prm: f64,
    reject_first_error: i32,
    prose_steps_mode: *const c_char,
    max_records: usize,
) -> *mut c_char {
    catch_unwind(|| {
        let Some(inp) = (unsafe { cstr_to_str(input_path) }) else {
            return into_c_ptr(String::from("{\"error\":\"input_path is required\"}"));
        };
        let Some(pass_p) = (unsafe { cstr_to_str(out_pass) }) else {
            return into_c_ptr(String::from("{\"error\":\"out_pass is required\"}"));
        };
        let rej_p = unsafe { cstr_to_str(out_reject) };
        let pmode = unsafe { cstr_to_str(prose_steps_mode) }.unwrap_or("extract");
        let max_rec = if max_records == 0 {
            None
        } else {
            Some(max_records)
        };
        match api::filter_dataset_json(
            inp,
            pass_p,
            rej_p,
            min_prm,
            reject_first_error != 0,
            pmode,
            max_rec,
        ) {
            Ok(j) => into_c_ptr(j),
            Err(e) => into_c_ptr(format!("{{\"error\":\"{}\"}}", e.replace('"', "\\\""))),
        }
    })
    .unwrap_or_else(|_| into_c_ptr(String::from("{\"error\":\"panic\"}")))
}

/// # Safety
/// `eq` and `var` must be valid NUL-terminated UTF-8 C strings (`var` may be NULL, defaulting to `"x"`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_solve(eq: *const c_char, var: *const c_char) -> *mut c_char {
    catch_unwind(|| {
        let Some(e) = (unsafe { cstr_to_str(eq) }) else {
            return into_c_ptr(String::from("ERR:invalid_utf8_or_null"));
        };
        let v = unsafe { cstr_to_str(var) }.unwrap_or("x");
        match api::solve_str(e, v) {
            Ok(s) => into_c_ptr(s),
            Err(err) => into_c_ptr(format!("ERR:{err}")),
        }
    })
    .unwrap_or_else(|_| into_c_ptr(String::from("ERR:panic")))
}

/// # Safety
/// `expr` and `var` must be valid NUL-terminated UTF-8 C strings (`var` may be NULL, defaulting to `"x"`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_integrate(expr: *const c_char, var: *const c_char) -> *mut c_char {
    catch_unwind(|| {
        let Some(e) = (unsafe { cstr_to_str(expr) }) else {
            return into_c_ptr(String::from("ERR:invalid_utf8_or_null"));
        };
        let v = unsafe { cstr_to_str(var) }.unwrap_or("x");
        match api::integrate_str(e, v) {
            Ok(s) => into_c_ptr(s),
            Err(err) => into_c_ptr(format!("ERR:{err}")),
        }
    })
    .unwrap_or_else(|_| into_c_ptr(String::from("ERR:panic")))
}

/// # Safety
/// `expr`, `var`, and `point` must be valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_limit(
    expr: *const c_char,
    var: *const c_char,
    point: *const c_char,
) -> *mut c_char {
    catch_unwind(|| {
        let Some(e) = (unsafe { cstr_to_str(expr) }) else {
            return into_c_ptr(String::from("ERR:invalid_utf8_or_null"));
        };
        let v = unsafe { cstr_to_str(var) }.unwrap_or("x");
        let p = unsafe { cstr_to_str(point) }.unwrap_or("0");
        match api::limit_str(e, v, p) {
            Ok(s) => into_c_ptr(s),
            Err(err) => into_c_ptr(format!("ERR:{err}")),
        }
    })
    .unwrap_or_else(|_| into_c_ptr(String::from("ERR:panic")))
}

/// # Safety
/// `values_csv` must be a valid NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_stats_json(values_csv: *const c_char) -> *mut c_char {
    catch_unwind(|| {
        let Some(raw) = (unsafe { cstr_to_str(values_csv) }) else {
            return into_c_ptr(String::from("{\"error\":\"invalid_utf8_or_null\"}"));
        };
        into_c_ptr(api::stats_json(raw))
    })
    .unwrap_or_else(|_| into_c_ptr(String::from("{\"error\":\"panic\"}")))
}

/// # Safety
/// `xs_csv` and `ys_csv` must be valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_linreg_json(
    xs_csv: *const c_char,
    ys_csv: *const c_char,
) -> *mut c_char {
    catch_unwind(|| {
        let Some(xs) = (unsafe { cstr_to_str(xs_csv) }) else {
            return into_c_ptr(String::from("{\"error\":\"invalid_utf8_or_null\"}"));
        };
        let Some(ys) = (unsafe { cstr_to_str(ys_csv) }) else {
            return into_c_ptr(String::from("{\"error\":\"invalid_utf8_or_null\"}"));
        };
        into_c_ptr(api::linreg_json(xs, ys))
    })
    .unwrap_or_else(|_| into_c_ptr(String::from("{\"error\":\"panic\"}")))
}

/// # Safety
/// `op`, `matrix_a`, and `extra_b` must be valid NUL-terminated UTF-8 C strings (`extra_b` may be NULL).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_matrix_op_json(
    op: *const c_char,
    matrix_a: *const c_char,
    extra_b: *const c_char,
) -> *mut c_char {
    catch_unwind(|| {
        let Some(op_s) = (unsafe { cstr_to_str(op) }) else {
            return into_c_ptr(String::from("{\"ok\":false,\"error\":\"invalid_utf8_or_null\"}"));
        };
        let Some(ma_s) = (unsafe { cstr_to_str(matrix_a) }) else {
            return into_c_ptr(String::from("{\"ok\":false,\"error\":\"invalid_utf8_or_null\"}"));
        };
        let eb_s = unsafe { cstr_to_str(extra_b) }.unwrap_or("");
        into_c_ptr(api::matrix_op_json(op_s, ma_s, eb_s))
    })
    .unwrap_or_else(|_| into_c_ptr(String::from("{\"ok\":false,\"error\":\"panic\"}")))
}

/// # Safety
/// All non-NULL string pointers must be valid NUL-terminated UTF-8 C strings (`steps_joined` uses `" || "`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_diagnose_and_coach_json(
    problem: *const c_char,
    reference: *const c_char,
    model_answer: *const c_char,
    steps_joined: *const c_char,
    family: *const c_char,
    domain: *const c_char,
) -> *mut c_char {
    catch_unwind(|| {
        let prob = unsafe { cstr_to_str(problem) }.unwrap_or("");
        let Some(ref_s) = (unsafe { cstr_to_str(reference) }) else {
            return into_c_ptr(String::from("{\"error\":\"invalid_reference\"}"));
        };
        let model_s = unsafe { cstr_to_str(model_answer) }.unwrap_or("");
        let steps_raw = unsafe { cstr_to_str(steps_joined) }.unwrap_or("");
        let steps: Vec<&str> = steps_raw
            .split("||")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        let fam = unsafe { cstr_to_str(family) }.unwrap_or("");
        let dom = unsafe { cstr_to_str(domain) }.unwrap_or("");
        into_c_ptr(api::diagnose_and_coach_json(
            prob, ref_s, model_s, &steps, fam, dom,
        ))
    })
    .unwrap_or_else(|_| into_c_ptr(String::from("{\"error\":\"panic\"}")))
}

/// # Safety
/// `family_or_rule` and `exclude_fps_csv` must be valid NUL-terminated UTF-8 C strings (nullable).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_generate_drill_jsonl(
    family_or_rule: *const c_char,
    difficulty_tier: u8,
    count: usize,
    seed: u64,
    exclude_fps_csv: *const c_char,
) -> *mut c_char {
    catch_unwind(|| {
        let fam = unsafe { cstr_to_str(family_or_rule) }.unwrap_or("AlgebraicMismatch");
        let exc = unsafe { cstr_to_str(exclude_fps_csv) }.unwrap_or("");
        into_c_ptr(api::generate_drill_jsonl(
            fam,
            difficulty_tier,
            count,
            seed,
            exc,
        ))
    })
    .unwrap_or_else(|_| into_c_ptr(String::new()))
}

/// # Safety
/// `family_or_rule`, `exclude_fps_csv`, and `families_csv` must be valid NUL-terminated UTF-8 C strings (nullable).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_generate_drill_jsonl_filtered(
    family_or_rule: *const c_char,
    difficulty_tier: u8,
    count: usize,
    seed: u64,
    exclude_fps_csv: *const c_char,
    families_csv: *const c_char,
) -> *mut c_char {
    catch_unwind(|| {
        let fam = unsafe { cstr_to_str(family_or_rule) }.unwrap_or("AlgebraicMismatch");
        let exc = unsafe { cstr_to_str(exclude_fps_csv) }.unwrap_or("");
        let fams = unsafe { cstr_to_str(families_csv) }.unwrap_or("");
        into_c_ptr(api::generate_drill_jsonl_filtered(
            fam,
            difficulty_tier,
            count,
            seed,
            exc,
            fams,
        ))
    })
    .unwrap_or_else(|_| into_c_ptr(String::new()))
}

/// # Safety
/// `prompt` must be a valid NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_prompt_fingerprint(prompt: *const c_char) -> u64 {
    catch_unwind(|| {
        let s = unsafe { cstr_to_str(prompt) }.unwrap_or("");
        api::prompt_fingerprint_u64(s)
    })
    .unwrap_or(0)
}

/// # Safety
/// `lhs` and `rhs` must be valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_tcb_check_poly_eq(lhs: *const c_char, rhs: *const c_char) -> i32 {
    catch_unwind(|| {
        let Some(a) = (unsafe { cstr_to_str(lhs) }) else {
            return -1;
        };
        let Some(b) = (unsafe { cstr_to_str(rhs) }) else {
            return -1;
        };
        i32::from(api::tcb_check_poly_eq(a, b))
    })
    .unwrap_or(-1)
}

/// # Safety
/// `expr`, `var`, and `claimed` must be valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_tcb_check_deriv(
    expr: *const c_char,
    var: *const c_char,
    claimed: *const c_char,
) -> i32 {
    catch_unwind(|| {
        let Some(e_s) = (unsafe { cstr_to_str(expr) }) else {
            return -1;
        };
        let Some(v_s) = (unsafe { cstr_to_str(var) }) else {
            return -1;
        };
        let Some(c_s) = (unsafe { cstr_to_str(claimed) }) else {
            return -1;
        };
        i32::from(api::tcb_check_deriv(e_s, v_s, c_s))
    })
    .unwrap_or(-1)
}

/// # Safety
/// `steps_joined` must be a valid NUL-terminated UTF-8 C string (`||`-separated steps).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_score_proof_chain_tcb_json(steps_joined: *const c_char) -> *mut c_char {
    catch_unwind(|| {
        let Some(raw) = (unsafe { cstr_to_str(steps_joined) }) else {
            return into_c_ptr(String::from("{\"error\":\"invalid_utf8_or_null\"}"));
        };
        let steps: Vec<&str> = raw.split("||").map(str::trim).filter(|s| !s.is_empty()).collect();
        into_c_ptr(api::score_proof_chain_tcb_json(&steps))
    })
    .unwrap_or_else(|_| into_c_ptr(String::from("{\"error\":\"panic\"}")))
}

/// # Safety
/// `integrand`, `var`, and `claimed` must be valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_tcb_check_antideriv(
    integrand: *const c_char,
    var: *const c_char,
    claimed: *const c_char,
) -> i32 {
    catch_unwind(|| {
        let Some(i_s) = (unsafe { cstr_to_str(integrand) }) else {
            return -1;
        };
        let Some(v_s) = (unsafe { cstr_to_str(var) }) else {
            return -1;
        };
        let Some(c_s) = (unsafe { cstr_to_str(claimed) }) else {
            return -1;
        };
        i32::from(api::tcb_check_antideriv(i_s, v_s, c_s))
    })
    .unwrap_or(-1)
}

/// # Safety
/// `expr` must be a valid NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_eval_ball_json(expr: *const c_char) -> *mut c_char {
    catch_unwind(|| {
        let Some(e_s) = (unsafe { cstr_to_str(expr) }) else {
            return into_c_ptr(String::from("{\"ok\":false,\"error\":\"invalid_utf8_or_null\"}"));
        };
        into_c_ptr(api::eval_ball_json(e_s))
    })
    .unwrap_or_else(|_| into_c_ptr(String::from("{\"ok\":false,\"error\":\"panic\"}")))
}

/// # Safety
/// `level`, `trace_mode`, and `families_csv` must be valid NUL-terminated UTF-8 C strings (`families_csv` nullable).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_generate_dialogues_jsonl(
    level: *const c_char,
    count: usize,
    seed: u64,
    trace_mode: *const c_char,
    include_replay: bool,
    families_csv: *const c_char,
) -> *mut c_char {
    catch_unwind(|| {
        let lvl = unsafe { cstr_to_str(level) }.unwrap_or("L0");
        let tm = unsafe { cstr_to_str(trace_mode) }.unwrap_or("mixed");
        let fams = unsafe { cstr_to_str(families_csv) }.unwrap_or("");
        into_c_ptr(api::generate_dialogues_jsonl(
            lvl,
            count,
            seed,
            tm,
            include_replay,
            fams,
        ))
    })
    .unwrap_or_else(|_| into_c_ptr(String::new()))
}

/// # Safety
/// `level`, `trace_mode`, and `exclude_fps_csv` must be valid NUL-terminated UTF-8 C strings (`exclude_fps_csv` nullable).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_generate_level_exam_jsonl(
    level: *const c_char,
    count: usize,
    eval_seed: u64,
    trace_mode: *const c_char,
    exclude_fps_csv: *const c_char,
) -> *mut c_char {
    catch_unwind(|| {
        let lvl = unsafe { cstr_to_str(level) }.unwrap_or("L0");
        let tm = unsafe { cstr_to_str(trace_mode) }.unwrap_or("mixed");
        let exc = unsafe { cstr_to_str(exclude_fps_csv) }.unwrap_or("");
        into_c_ptr(api::generate_level_exam_jsonl(
            lvl, count, eval_seed, tm, exc,
        ))
    })
    .unwrap_or_else(|_| into_c_ptr(String::new()))
}

/// # Safety
/// `level`, `trace_mode`, and `exclude_fps_csv` must be valid NUL-terminated UTF-8 C strings (`exclude_fps_csv` nullable).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_generate_level_exam_multiturn_jsonl(
    level: *const c_char,
    count: usize,
    eval_seed: u64,
    trace_mode: *const c_char,
    exclude_fps_csv: *const c_char,
) -> *mut c_char {
    catch_unwind(|| {
        let lvl = unsafe { cstr_to_str(level) }.unwrap_or("L0");
        let tm = unsafe { cstr_to_str(trace_mode) }.unwrap_or("mixed");
        let exc = unsafe { cstr_to_str(exclude_fps_csv) }.unwrap_or("");
        into_c_ptr(api::generate_level_exam_multiturn_jsonl(
            lvl, count, eval_seed, tm, exc,
        ))
    })
    .unwrap_or_else(|_| into_c_ptr(String::new()))
}

/// # Safety
/// `families_csv` may be NULL or a valid NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_generate_didactic_jsonl(
    count: usize,
    seed: u64,
    families_csv: *const c_char,
) -> *mut c_char {
    catch_unwind(|| {
        let fams = unsafe { cstr_to_str(families_csv) }.unwrap_or("");
        into_c_ptr(api::generate_didactic_jsonl(count, seed, fams))
    })
    .unwrap_or_else(|_| into_c_ptr(String::new()))
}

/// # Safety
/// `prompt` must be a valid NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_normalized_math_signature(prompt: *const c_char) -> u64 {
    catch_unwind(|| {
        let Some(p) = (unsafe { cstr_to_str(prompt) }) else {
            return 0;
        };
        api::normalized_math_signature_u64(p)
    })
    .unwrap_or(0)
}

/// # Safety
/// `payload_json` must be a valid NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_verify_dialogue_json(payload_json: *const c_char) -> *mut c_char {
    catch_unwind(|| {
        let Some(p_s) = (unsafe { cstr_to_str(payload_json) }) else {
            return into_c_ptr(String::from("{\"verified\":false,\"reject_reason\":\"InvalidUtf8\",\"failed_turn\":0,\"answer_leaked\":false,\"tir_blocks_total\":0,\"turns\":[]}"));
        };
        into_c_ptr(api::verify_dialogue_json(p_s))
    })
    .unwrap_or_else(|_| into_c_ptr(String::from("{\"verified\":false,\"reject_reason\":\"Panic\",\"failed_turn\":0,\"answer_leaked\":false,\"tir_blocks_total\":0,\"turns\":[]}")))
}

/// # Safety
/// `lhs` and `rhs` must be valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_is_equiv_detailed_json(
    lhs: *const c_char,
    rhs: *const c_char,
    seed: u64,
) -> *mut c_char {
    catch_unwind(|| {
        let Some(a) = (unsafe { cstr_to_str(lhs) }) else {
            return into_c_ptr(String::from("{\"equivalent\":false,\"status\":\"Error\",\"method\":\"ffi\",\"reason\":\"invalid_utf8_or_null\"}"));
        };
        let Some(b) = (unsafe { cstr_to_str(rhs) }) else {
            return into_c_ptr(String::from("{\"equivalent\":false,\"status\":\"Error\",\"method\":\"ffi\",\"reason\":\"invalid_utf8_or_null\"}"));
        };
        let mut budget = Budget::default_native();
        let res = qedx_verify::is_equiv_str_with_options(
            a,
            b,
            qedx_verify::EquivMode::StrictDomain,
            seed,
            &mut budget,
        );
        let (status, reason) = match &res.status {
            qedx_verify::EquivStatus::Equivalent => ("Equivalent", ""),
            qedx_verify::EquivStatus::NotEquivalent(r) => ("NotEquivalent", r.as_str()),
            qedx_verify::EquivStatus::Indeterminate(r) => ("Indeterminate", r.as_str()),
        };
        into_c_ptr(format!(
            "{{\"equivalent\":{},\"status\":\"{}\",\"method\":\"{}\",\"reason\":\"{}\"}}",
            res.equivalent,
            status,
            json_escape_local(res.method),
            json_escape_local(reason),
        ))
    })
    .unwrap_or_else(|_| into_c_ptr(String::from("{\"equivalent\":false,\"status\":\"Error\",\"method\":\"ffi\",\"reason\":\"panic\"}")))
}

fn json_escape_local(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

fn split_json_top(s: &str) -> Vec<&str> {
    let inner = s.trim();
    if inner.is_empty() {
        return Vec::new();
    }
    let mut parts = Vec::new();
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    let mut start = 0usize;
    for (idx, ch) in inner.char_indices() {
        if in_str {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '[' | '{' => depth += 1,
            ']' | '}' => depth -= 1,
            ',' if depth == 0 => {
                parts.push(inner[start..idx].trim());
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = inner[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

fn unquote_json_str(s: &str) -> Result<String, String> {
    let t = s.trim();
    if !(t.starts_with('"') && t.ends_with('"')) {
        return Ok(t.to_string());
    }
    let mut out = String::new();
    let mut chars = t[1..t.len() - 1].chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some(o) => out.push(o),
                None => return Err(String::from("dangling escape")),
            }
        } else {
            out.push(ch);
        }
    }
    Ok(out)
}

fn parse_tcb_rat_json_elem(s: &str) -> Result<qedx_tcb::TcbRat, String> {
    let raw = unquote_json_str(s)?;
    let t = raw.trim();
    if let Some((num_s, den_s)) = t.split_once('/') {
        let num = num_s
            .trim()
            .parse::<i64>()
            .map_err(|_| format!("invalid rat num: {t}"))?;
        let den = den_s
            .trim()
            .parse::<i64>()
            .map_err(|_| format!("invalid rat den: {t}"))?;
        qedx_tcb::TcbRat::new(
            qedx_tcb::TcbInt::from_i64(num),
            qedx_tcb::TcbInt::from_i64(den),
        )
        .ok_or_else(|| format!("zero denominator in TcbRat: {t}"))
    } else if let Ok(v) = t.parse::<i64>() {
        Ok(qedx_tcb::TcbRat::from_i64(v))
    } else {
        qedx_tcb::parse_decimal_or_int(t).ok_or_else(|| format!("invalid TcbRat: {t}"))
    }
}

fn parse_tcb_matrix_json(s: &str) -> Result<Vec<Vec<qedx_tcb::TcbRat>>, String> {
    let t = s.trim();
    let inner = t
        .strip_prefix('[')
        .and_then(|x| x.strip_suffix(']'))
        .ok_or_else(|| String::from("expected JSON 2D array"))?;
    let mut rows = Vec::new();
    for r in split_json_top(inner) {
        let r_inner = r
            .trim()
            .strip_prefix('[')
            .and_then(|x| x.strip_suffix(']'))
            .ok_or_else(|| String::from("expected JSON row array"))?;
        let mut row = Vec::new();
        for cell in split_json_top(r_inner) {
            row.push(parse_tcb_rat_json_elem(cell)?);
        }
        rows.push(row);
    }
    Ok(rows)
}

fn parse_tcb_tensor3_json(s: &str) -> Result<Vec<Vec<Vec<qedx_tcb::TcbRat>>>, String> {
    let t = s.trim();
    let inner = t
        .strip_prefix('[')
        .and_then(|x| x.strip_suffix(']'))
        .ok_or_else(|| String::from("expected JSON 3D array"))?;
    let mut out = Vec::new();
    for m in split_json_top(inner) {
        out.push(parse_tcb_matrix_json(m)?);
    }
    Ok(out)
}

fn tcb_receipt_json(res: Result<qedx_tcb::ProofReceipt, qedx_tcb::TcbError>) -> String {
    match res {
        Ok(rec) => format!(
            "{{\"ok\":true,\"kind\":\"{}\",\"steps_checked\":{},\"error\":\"\"}}",
            json_escape_local(rec.kind),
            rec.steps_checked
        ),
        Err(e) => format!(
            "{{\"ok\":false,\"kind\":\"\",\"steps_checked\":0,\"error\":\"{}\"}}",
            json_escape_local(&e.to_string())
        ),
    }
}

/// # Safety
/// `d_k_json` and `d_kp1_json` must be valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_tcb_check_exactness_json(
    d_k_json: *const c_char,
    d_kp1_json: *const c_char,
) -> *mut c_char {
    catch_unwind(|| {
        let Some(a_s) = (unsafe { cstr_to_str(d_k_json) }) else {
            return into_c_ptr(String::from("{\"ok\":false,\"error\":\"invalid_utf8_or_null\"}"));
        };
        let Some(b_s) = (unsafe { cstr_to_str(d_kp1_json) }) else {
            return into_c_ptr(String::from("{\"ok\":false,\"error\":\"invalid_utf8_or_null\"}"));
        };
        let d_k = match parse_tcb_matrix_json(a_s) {
            Ok(m) => m,
            Err(e) => return into_c_ptr(format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape_local(&e))),
        };
        let d_kp1 = match parse_tcb_matrix_json(b_s) {
            Ok(m) => m,
            Err(e) => return into_c_ptr(format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape_local(&e))),
        };
        let cert = qedx_tcb::ProofCert::ChainComplexExactness {
            d_k,
            d_k_plus_1: d_kp1,
        };
        into_c_ptr(tcb_receipt_json(qedx_tcb::check_certificate(&cert)))
    })
    .unwrap_or_else(|_| into_c_ptr(String::from("{\"ok\":false,\"error\":\"panic\"}")))
}

/// # Safety
/// `struct_json` must be a valid NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_tcb_check_lie_jacobi_json(struct_json: *const c_char) -> *mut c_char {
    catch_unwind(|| {
        let Some(s) = (unsafe { cstr_to_str(struct_json) }) else {
            return into_c_ptr(String::from("{\"ok\":false,\"error\":\"invalid_utf8_or_null\"}"));
        };
        let structure = match parse_tcb_tensor3_json(s) {
            Ok(t) => t,
            Err(e) => return into_c_ptr(format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape_local(&e))),
        };
        let cert = qedx_tcb::ProofCert::LieJacobiCheck { structure };
        into_c_ptr(tcb_receipt_json(qedx_tcb::check_certificate(&cert)))
    })
    .unwrap_or_else(|_| into_c_ptr(String::from("{\"ok\":false,\"error\":\"panic\"}")))
}

/// # Safety
/// `steps_json` must be a valid NUL-terminated UTF-8 C string encoding
/// `[["lhs", "rhs", "Refl|PolyRingEq|DiffEq|AddSame|MulNonZero", "arg"], ...]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_tcb_check_chain_json(
    steps_json: *const c_char,
    equality_only: i32,
) -> *mut c_char {
    catch_unwind(|| {
        let Some(raw) = (unsafe { cstr_to_str(steps_json) }) else {
            return into_c_ptr(String::from("{\"ok\":false,\"error\":\"invalid_utf8_or_null\"}"));
        };
        let inner = match raw.trim().strip_prefix('[').and_then(|x| x.strip_suffix(']')) {
            Some(x) => x,
            None => return into_c_ptr(String::from("{\"ok\":false,\"error\":\"expected JSON array\"}")),
        };
        let mut steps = Vec::new();
        for item in split_json_top(inner) {
            let item_in = match item.trim().strip_prefix('[').and_then(|x| x.strip_suffix(']')) {
                Some(x) => x,
                None => return into_c_ptr(String::from("{\"ok\":false,\"error\":\"expected step array\"}")),
            };
            let cols = split_json_top(item_in);
            if cols.len() < 3 {
                return into_c_ptr(String::from("{\"ok\":false,\"error\":\"step requires [lhs, rhs, rule, ...]\"}"));
            }
            let lhs_s = match unquote_json_str(cols[0]) {
                Ok(s) => s,
                Err(e) => return into_c_ptr(format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape_local(&e))),
            };
            let rhs_s = match unquote_json_str(cols[1]) {
                Ok(s) => s,
                Err(e) => return into_c_ptr(format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape_local(&e))),
            };
            let rule_s = match unquote_json_str(cols[2]) {
                Ok(s) => s,
                Err(e) => return into_c_ptr(format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape_local(&e))),
            };
            let arg_s = if cols.len() >= 4 {
                match unquote_json_str(cols[3]) {
                    Ok(s) => s,
                    Err(e) => return into_c_ptr(format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape_local(&e))),
                }
            } else {
                String::new()
            };
            let lhs = match qedx_tcb::parse_tcb_term(&lhs_s) {
                Ok(t) => t,
                Err(e) => return into_c_ptr(format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape_local(&e))),
            };
            let rhs = match qedx_tcb::parse_tcb_term(&rhs_s) {
                Ok(t) => t,
                Err(e) => return into_c_ptr(format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape_local(&e))),
            };
            let rule = match rule_s.as_str() {
                "Refl" => qedx_tcb::AxiomRule::Refl,
                "PolyRingEq" => qedx_tcb::AxiomRule::PolyRingEq,
                "DiffEq" => qedx_tcb::AxiomRule::DiffEq(arg_s),
                "AddSame" => match qedx_tcb::parse_tcb_term(&arg_s) {
                    Ok(d) => qedx_tcb::AxiomRule::AddSame(d),
                    Err(e) => return into_c_ptr(format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape_local(&e))),
                },
                "MulNonZero" => match parse_tcb_rat_json_elem(&arg_s) {
                    Ok(k) => qedx_tcb::AxiomRule::MulNonZero(k),
                    Err(e) => return into_c_ptr(format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape_local(&e))),
                },
                other => {
                    return into_c_ptr(format!(
                        "{{\"ok\":false,\"error\":\"unknown axiom rule: {}\"}}",
                        json_escape_local(other)
                    ));
                }
            };
            steps.push((lhs, rhs, rule));
        }
        let cert = if equality_only != 0 {
            qedx_tcb::ProofCert::EquationalChain { steps }
        } else {
            qedx_tcb::ProofCert::DerivationChain { steps }
        };
        into_c_ptr(tcb_receipt_json(qedx_tcb::check_certificate(&cert)))
    })
    .unwrap_or_else(|_| into_c_ptr(String::from("{\"ok\":false,\"error\":\"panic\"}")))
}

/// # Safety
/// `ptr` must have been allocated by `qedx_*` and not previously freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qedx_free_str(ptr: *mut c_char) {
    if !ptr.is_null() {
        drop(unsafe { CString::from_raw(ptr) });
    }
}
