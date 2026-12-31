use intlinprog_core::Model;
fn main() -> Result<(), String> {
    let m: Model = serde_json::from_reader(std::io::stdin().lock()).map_err(|e| e.to_string())?;
    let s = match std::env::args().nth(1).as_deref() {
        Some("linprog") => m.linprog(),
        Some("interior") => m.interior(),
        Some("intlinprog") => m.intlinprog(100_000),
        Some("coneprog") => m.coneprog(),
        _ => return Err("expected linprog, interior, intlinprog or coneprog".into()),
    }
    .map_err(|e| format!("{e:?}"))?;
    println!("{}", serde_json::to_string(&s).map_err(|e| e.to_string())?);
    Ok(())
}
