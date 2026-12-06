use qedx_core::{Budget, ExprArena, simplify_identities, verify_graph};
use qedx_parse::{ParseMode, parse_expr};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

const TOKENS: [&str; 24] = [
    "x",
    "y",
    "0",
    "1",
    "2",
    "3",
    "1/2",
    "pi",
    "e",
    "+",
    "-",
    "*",
    "/",
    "^",
    "(",
    ")",
    "sin(",
    "cos(",
    "ln(",
    "exp(",
    "sqrt(",
    r"\frac{1}{2}",
    r"\boxed{",
    "}",
];

#[test]
fn adversarial_parser_simplifier_never_panics_and_always_verifies_5000() {
    let mut rng = Rng(0xbadc_0ffe_e001_u64);
    let mut verified_count = 0usize;

    for i in 0..5_000_usize {
        let len = (rng.next() % 10) + 1;
        let mut expr_s = String::new();
        for _ in 0..len {
            let tok = TOKENS[(rng.next() as usize) % TOKENS.len()];
            expr_s.push_str(tok);
            if (rng.next() & 1) == 0 {
                expr_s.push(' ');
            }
        }
        let mode = if i.is_multiple_of(2) {
            ParseMode::Strict
        } else {
            ParseMode::Lenient
        };

        let mut arena = ExprArena::new();
        let mut budget = Budget::default_wasm();
        if let Ok(root) = parse_expr(&expr_s, mode, &mut arena, &mut budget)
            && let Ok(graph) = simplify_identities(&mut arena, root, &mut budget)
        {
            verify_graph(&arena, &graph, &mut budget)
                .unwrap_or_else(|e| panic!("verify_graph failed on '{expr_s}': {e}"));
            verified_count += 1;
        }
    }

    assert!(verified_count > 100);
}
