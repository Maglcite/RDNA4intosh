// reject_reason <in.ll>: why the structured control-flow tier refuses each function of an AIR module (None = accepted), plus the
// loop classes and the irreducible / straddling regions the diagnostics report.
fn main() {
    let path = std::env::args().nth(1).expect("usage: reject_reason <in.ll>");
    let text = std::fs::read_to_string(&path).expect("read");
    match metal2vulkan::native::structured_reject_reasons(&text) {
        Ok(v) => for (i, r) in v.iter().enumerate() { println!("fn {i}: {}", r.clone().unwrap_or_else(|| "ACCEPTED".into())); },
        Err(e) => println!("structured_reject_reasons: ERR {e}"),
    }
    match metal2vulkan::native::irreducible_region_report(&text) { Ok(v) => { println!("irreducible regions: {}", v.len()); for l in v.iter().take(12) { println!("  {:?}", l); } }, Err(e) => println!("irreducible: ERR {e}") }
    match metal2vulkan::native::straddle_region_report(&text) { Ok(v) => { println!("straddle regions: {}", v.len()); for l in v.iter().take(12) { println!("  {:?}", l); } }, Err(e) => println!("straddle: ERR {e}") }
    match metal2vulkan::native::cond_other_witness_report(&text) { Ok(v) => { println!("cond-other witnesses: {}", v.len()); for l in v.iter().take(12) { println!("  {:?}", l); } }, Err(e) => println!("cond-other: ERR {e}") }
}
