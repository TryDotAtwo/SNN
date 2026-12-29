//! From repository root. Read the per-device records and preserve their identity.
use std::{fmt::Write, fs};
mod chaos_view;
const ROOT: &str = "results/events/chaos";
const NAMES: [&str; 5] = ["SNN", "FiTS", "LIF", "GRU", "Transformer"];
fn number(s: &str) -> f64 {
    s.parse().unwrap()
}
fn main() {
    let mut csv = String::new();
    let mut curves =
        String::from("instance,streams,model,epoch,seconds,val_r2_1,val_r2_3,rmse1,rmse3\n");
    let mut report=String::from("# Прогноз на кольце связанных логистических отображений\n\n[Методика и выводы](README.md) · [Все тестовые метрики](test.csv) · [Валидация и время обучения по эпохам](curves.csv)\n\nВ ячейках приведены R² через один шаг, R² через три шага и среднее время на всё кольцо в микросекундах. Жирным выделено наибольшее R² на шаг вперёд в строке. Числа округлены после сравнения.\n\n| Узлов | SNN | FiTS | LIF | GRU | Трансформер |\n|---:|---:|---:|---:|---:|---:|\n");
    let mut caps = [0; 5];
    let mut device = String::new();
    for n in [1, 4, 16, 64, 256, 998, 1024] {
        let id = if [1024, 1, 16, 256].contains(&n) {
            66470614
        } else {
            66470704
        };
        let path = format!("{ROOT}/{id}/out");
        let mut scores = vec![];
        for (i, m) in NAMES.iter().enumerate() {
            let stem = format!("{path}/{n}_{m}");
            let raw = fs::read_to_string(format!("{stem}.csv")).unwrap();
            let mut lines = raw.lines();
            let h = lines.next().unwrap();
            if csv.is_empty() {
                writeln!(csv, "instance,{h}").unwrap();
            }
            let r = lines.next().unwrap();
            writeln!(csv, "{id},{r}").unwrap();
            let a: Vec<_> = r.split(',').collect();
            let (now, next, t) = (number(a[4]), number(a[5]), number(a[8]));
            if now >= 0.90 && t <= 1000. {
                caps[i] = n;
            }
            if i == 0 {
                writeln!(
                    device,
                    "| {n} | [{id}]({id}/out/device.txt) | {:.4} | {} | {} | {} | {} | {} | {} |",
                    number(a[2]),
                    a[11],
                    a[13],
                    a[14],
                    a[15],
                    a[16],
                    a[17]
                )
                .unwrap();
            }
            scores.push((now, next, t));
            for line in fs::read_to_string(format!("{stem}.curve"))
                .unwrap()
                .lines()
                .skip(1)
            {
                writeln!(curves, "{id},{n},{m},{line}").unwrap();
            }
        }
        let top = scores.iter().map(|r| r.0).fold(f64::NEG_INFINITY, f64::max);
        write!(report, "| {n} |").unwrap();
        for (a, b, t) in scores {
            let mark = if a == top { "**" } else { "" };
            write!(report, " {mark}{a:.3}{mark} / {b:.3} / {t:.1} |").unwrap();
        }
        report.push('\n');
    }
    report.push_str(
        "\n### Максимальное проверенное число потоков при R² ≥ 0,90 и времени до 1 мс\n\n",
    );
    for (m, cap) in NAMES.iter().zip(caps) {
        let s = if cap == 0 {
            "ни одного размера".into()
        } else {
            format!("{cap}")
        };
        writeln!(report, "- {m} — {s}").unwrap();
    }
    report.push_str("\n### Динамика генератора и обучение SNN\n\nλ — оценка максимального показателя Ляпунова за один шаг в натуральных логарифмах. Числа справа показывают, сколько параметров выбранного чекпойнта отличались от инициализации. Для весов сравниваются мастер-копии FP32 до квантования.\n\n| Узлов | Инстанс | λ | Локальные веса и смещения | Пороги | Утечки | Динамика | Входы | Дальние связи |\n|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    report.push_str(&device);
    chaos_view::render(&csv);
    for (f, s) in [
        ("test.csv", csv),
        ("curves.csv", curves),
        ("tables.md", report),
    ] {
        fs::write(format!("{ROOT}/{f}"), s).unwrap();
    }
}
