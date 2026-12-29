//! Pick a batch-aligned transformer beam using elapsed time alone.
use std::fs;

fn measured(model: &str, w: usize) -> f64 {
    let path = format!("metrics/{model}_test_e80_w{w}_summary.csv");
    let csv = fs::read_to_string(path).unwrap();
    csv.lines()
        .nth(1)
        .unwrap()
        .split(',')
        .nth(6)
        .unwrap()
        .parse()
        .unwrap()
}
fn main() {
    let budget = measured("joint", 256);
    let mut widths = vec![256, 1280];
    widths.extend(
        std::env::args()
            .skip(1)
            .map(|x| x.parse::<usize>().unwrap()),
    );
    let mut times: Vec<_> = widths.iter().map(|&w| (w, measured("trans", w))).collect();
    times.sort_by(|x, y| (x.1 - budget).abs().total_cmp(&(y.1 - budget).abs()));
    let (a, ta) = times[0];
    let (b, tb) = times[1];
    eprintln!("budget={budget:.4}s closest={a} measured={ta:.4}s");
    if (ta / budget - 1.).abs() <= 0.05 {
        println!("0");
        return;
    }
    // On 3x3, successful searches use fewer layers as the beam grows.
    // The first large extrapolation uses the slope in log time vs log width.
    // Near the target a secant step corrects the measured residual.
    let big = std::path::Path::new("out/hard18.csv").exists();
    let alpha = (ta / tb).ln() / (a as f64 / b as f64).ln();
    let estimate = if big && widths.len() == 2 && budget > ta * 1.5 && (0.5..1.3).contains(&alpha) {
        a as f64 * (budget / ta).powf(1. / alpha)
    } else if (ta - tb) * (a as f64 - b as f64) > 0. {
        a as f64 + (budget - ta) * (a as f64 - b as f64) / (ta - tb)
    } else {
        a as f64 * budget / ta
    };
    let w = ((estimate / 32.).round() as usize).clamp(1, if big { 512 } else { 128 }) * 32;
    println!("{}", if widths.contains(&w) { 0 } else { w });
}
