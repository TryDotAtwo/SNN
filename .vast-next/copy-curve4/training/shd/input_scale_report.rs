//! rustc --edition 2021 -O training/shd/input_scale_report.rs -o gain_report
//! Run from the repository root after copying each scale/<task> into the root below.
use std::{collections::BTreeMap, fmt::Write, fs, path::Path};
const BASE: &str = "results/events/input_scale";
const TASKS: [(&str, &str); 5] = [
    ("speech", "SHD"),
    ("ntid", "N-TIDIGITS18"),
    ("gesture", "DVS Gesture"),
    ("nmnist", "N-MNIST"),
    ("har", "UCI HAR"),
];
fn text(file: &str) -> String {
    fs::read_to_string(file).unwrap_or_else(|e| panic!("{file}: {e}"))
}
fn fields(file: &str) -> BTreeMap<String, f64> {
    let content = text(file);
    let mut lines = content.lines();
    lines
        .next()
        .unwrap()
        .split(',')
        .zip(lines.next().unwrap().split(','))
        .filter_map(|(k, v)| Some((k.to_string(), v.parse().ok()?)))
        .collect()
}
#[derive(Default)]
struct Row {
    pct: u16,
    selected: bool,
    valid: f64,
    val_loss: f64,
    accuracy: f64,
    loss: f64,
    n: f64,
    correct: u32,
    spikes: f64,
    active: f64,
    emitted: f64,
    rate: f64,
    updates: f64,
    p50: f64,
    p95: f64,
    census_acc: f64,
}
fn scale(p: u16) -> String {
    format!("{:.2}", f64::from(p) * 0.01)
        .trim_end_matches('0')
        .trim_end_matches('.')
        .replace('.', ",")
}
fn f(v: f64, d: usize) -> String {
    format!("{v:.d$}").replace('.', ",")
}
fn parse(task: &str, csv: &mut String) -> Vec<Row> {
    let root = format!("{BASE}/{task}");
    let chosen: u16 = text(&format!("{root}/selected_percent.txt"))
        .trim()
        .parse()
        .unwrap();
    let mut rows = Vec::new();
    for (pos, line) in text(&format!("{root}/validation.csv"))
        .lines()
        .skip(1)
        .enumerate()
    {
        let mut line = line.split(',');
        let pct: u16 = line.next().unwrap().parse().unwrap();
        let nval: u32 = line.next().unwrap().parse().unwrap();
        let vacc: f64 = line.next().unwrap().parse().unwrap();
        let vloss: f64 = line.next().unwrap().parse().unwrap();
        let d = format!("{root}/p{pct:03}");
        let b = fields(&format!("{d}/benchmark.csv"));
        let a = fields(&format!("{d}/activity.csv"));
        let n = b["samples"];
        assert_eq!(n, a["samples"]);
        let total = a["hidden_spikes"];
        let spikes = total / n;
        let active = spikes / b["neuron_updates_per_example"];
        let rate = b["examples_per_second"];
        let updates = b["end_to_end_neuron_updates_per_second"];
        let census_acc = text(&format!("{d}/census_accuracy.txt"))
            .trim()
            .parse()
            .unwrap();
        let r = Row {
            pct,
            selected: pct == chosen,
            valid: vacc,
            val_loss: vloss,
            accuracy: b["accuracy"],
            loss: b["loss"],
            n,
            correct: (n * b["accuracy"]).round() as u32,
            spikes,
            active,
            emitted: spikes * rate,
            rate,
            updates,
            p50: 1000. * b["wall_ms_p50"],
            p95: 1000. * b["wall_ms_p95"],
            census_acc,
        };
        let dir = if matches!(task, "speech" | "gesture") {
            "paired_4090"
        } else {
            "expanded"
        };
        let cells = vec![
            task.to_string(),
            (pos + 1).to_string(),
            format!("{:.2}", pct as f64 / 100.),
            (pct == chosen).to_string(),
            nval.to_string(),
            format!("{:.9}", r.valid),
            format!("{:.9}", r.val_loss),
            format!("{:.0}", r.n),
            r.correct.to_string(),
            format!("{:.8}", r.accuracy),
            format!("{:.8}", r.loss),
            format!("{:.3}", r.rate),
            format!("{:.3}", r.p50),
            format!("{:.3}", r.p95),
            format!("{total:.0}"),
            format!("{:.3}", r.spikes),
            format!("{:.6}", 100. * r.active),
            format!("{:.0}", r.emitted),
            format!("{:.0}", r.updates),
            format!("{:.8}", r.census_acc),
            b["neurons"].to_string(),
            b["ticks"].to_string(),
            b["seed"].to_string(),
            format!("results/events/{dir}/{task}/out/native/weights.f32le"),
            d,
        ];
        writeln!(csv, "{}", cells.join(",")).unwrap();
        rows.push(r);
    }
    rows.sort_by_key(|r| r.pct);
    rows
}
fn table(md: &mut String, title: &str, task: &str, rows: &[Row]) {
    let b = rows.iter().find(|r| r.pct == 100).unwrap();
    let pick = rows.iter().find(|r| r.selected).unwrap();
    writeln!(md,"\n## {title}\n\nПо [валидации]({task}/validation.csv) выбран ×{}. На тесте при нём верно {} из {:.0}. При ×1 верно {}. [Карта и окружение]({task}/host.txt).\n",scale(pick.pct),pick.correct,pick.n,b.correct).unwrap();
    md.push_str("| Масштаб | Вал., % | Тест, % | Активность, % | Спайков на пример | Спайков/с, млрд | Примеров/с | Δ к ×1, % | p50 / p95, мкс | Обновлений/с, млрд |\n|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|\n");
    for r in rows {
        let mark = if r.selected { "**" } else { "" };
        writeln!(md,"| {mark}[×{}]({task}/p{:03}/benchmark.csv){mark} | {} | {} | {} | [{:.0}]({task}/p{:03}/activity.csv) | {} | {:.0} | {} | {} / {} | {} |",
        scale(r.pct),r.pct,f(100.*r.valid,2),f(100.*r.accuracy,2),f(100.*r.active,3),r.spikes,r.pct,f(r.emitted/1e9,2),r.rate,f(100.*(r.rate/b.rate-1.),2),f(r.p50,1),f(r.p95,1),f(r.updates/1e9,1)).unwrap();
    }
}

fn chart(tasks: &[(&str, &str, Vec<Row>)]) -> String {
    let mut svg = String::from(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1260" height="1018" viewBox="0 0 1260 1018">
<title>Влияние амплитуды входного тока на пять задач</title>
<desc>По строкам показаны пять наборов данных. В столбцах показаны точность, доля срабатываний и пропускная способность. Метки указывают масштаб, выбранный на валидации.</desc>
<rect width="1260" height="1018" fill="#f4f7f8"/><style>
text{font-family:Segoe UI,Arial,sans-serif;fill:#193143;font-variant-numeric:tabular-nums}
.label{font-size:13px;fill:#526876}
.axis{font-size:12px;fill:#526876;text-anchor:middle}
.left{font-size:12px;fill:#506675;text-anchor:end}
.dataset{font-size:17px;font-weight:650}
.note{font-size:14px;fill:#3c5668}
</style>
<text x="30" y="42" font-size="27" font-weight="700">Как входной ток меняет работу полной SNN</text>
<text x="30" y="71" class="note">RTX 3070 · 1 059 840 нейронов · 100 тактов · фиксированные веса</text>
<path stroke="#6d7e8d" stroke-dasharray="4 3" d="M 750 55 v20"/><text x="762" y="70" class="note">Исходный ×1</text>
<circle cx="926" cy="65" r="5" fill="#fff" stroke="#163750" stroke-width="2.5"/><text x="940" y="70" class="note">Выбор по валидации</text>
"##,
    );
    let all = tasks.iter().flat_map(|t| t.2.iter());
    let max_active = (all.clone().map(|r| r.active * 100.).fold(0., f64::max) / 2.).ceil() * 2.;
    let r0 =
        (all.clone().map(|r| r.rate).fold(f64::INFINITY, f64::min) / 100.).floor() * 100. - 100.;
    let r1 = (all.map(|r| r.rate).fold(0., f64::max) / 100.).ceil() * 100. + 100.;
    let colors = ["#14628b", "#067b68", "#ad531c"];
    for (j, name) in [
        "Точность на тесте, %",
        "Срабатываний за такт, %",
        "Примеров в секунду",
    ]
    .iter()
    .enumerate()
    {
        let x = 340 + 356 * j;
        writeln!(svg,"<text x=\"{x}\" y=\"108\" text-anchor=\"middle\" font-size=\"16\" font-weight=\"650\" style=\"fill:{}\">{name}</text>",colors[j]).unwrap();
    }
    for (i, (_, title, rows)) in tasks.iter().enumerate() {
        let y = 122. + i as f64 * 162.;
        let pick = rows.iter().find(|r| r.selected).unwrap();
        writeln!(
            svg,
            r##"<rect x="16" y="{y}" width="1228" height="154" rx="11" fill="#fff"/>
        <text x="28" y="{}" class="dataset">{title}</text>
        <text x="28" y="{}" class="label">Выбран ×{}</text>
        <text x="28" y="{}" class="label">Тест {}%</text>"##,
            y + 54.,
            y + 80.,
            scale(pick.pct),
            y + 101.,
            f(pick.accuracy * 100., 2)
        )
        .unwrap();
        for j in 0..3 {
            let x0 = 198. + j as f64 * 356.;
            let x = |pct: u16| x0 + 72. * ((pct as f64 / 100.).log2() + 2.);
            let (bottom, top) = [(0., 100.), (0., max_active), (r0, r1)][j];
            let ypos = |value: f64| y + 118. - 99. * (value - bottom) / (top - bottom);
            let val = |r: &Row| [100. * r.accuracy, 100. * r.active, r.rate][j];
            let color = colors[j];
            for v in [bottom, (bottom + top) * 0.5, top] {
                let py = ypos(v);
                writeln!(svg,r##"<path d="M{x0} {py:.2}h288" stroke="#dde6ea"/><text x="{}" y="{:.2}" class="left">{v:.0}</text>"##,x0-9.,py+4.).unwrap();
            }
            for p in [25, 50, 100, 200, 400] {
                writeln!(
                    svg,
                    r#"<text x="{}" y="{}" class="axis">×{}</text>"#,
                    x(p),
                    y + 139.,
                    scale(p)
                )
                .unwrap();
            }
            writeln!(
                svg,
                r##"<path d="M{} {}v99" stroke="#87949f" stroke-dasharray="4 3"/>"##,
                x(100),
                y + 19.
            )
            .unwrap();
            let mut points = String::new();
            for r in rows {
                write!(points, "{:.2},{:.2} ", x(r.pct), ypos(val(r))).unwrap();
            }
            writeln!(svg,r#"<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.2" stroke-linejoin="round"/>"#).unwrap();
            for r in rows {
                let (radius, fill, sw) = if r.selected {
                    (5., "white", 2.5)
                } else {
                    (2.7, color, 0.)
                };
                writeln!(svg,r#"<circle cx="{:.2}" cy="{:.2}" r="{}" fill="{fill}" stroke="{color}" stroke-width="{sw}"><title>×{} · {}</title></circle>"#,x(r.pct),ypos(val(r)),radius,scale(r.pct),f(val(r),if j==2{0}else{2})).unwrap();
            }
        }
    }
    svg.push_str(r#"<text x="29" y="964" class="note">Горизонтальная ось показывает масштаб тока после log(1 + число событий). Каждый соседний штрих соответствует удвоению.</text>
    <text x="29" y="988" class="note">Активность измерена отдельным проходом. Для скорости шкала начинается выше нуля. Сравнивайте скорости внутри строки.</text></svg>"#);
    svg
}

fn main() {
    let mut csv=String::from("task,run_order,input_scale,selected_by_validation,val_n,val_accuracy,val_loss,test_n,correct,test_accuracy,test_loss,examples_per_s,p50_us,p95_us,hidden_spikes_test,spikes_per_example,firing_percent,estimated_spikes_per_s,updates_per_s,census_accuracy,neurons,ticks,seed,checkpoint,source\n");
    let mut md=String::from("# Изменение амплитуды входа без переобучения\n\n[Выводы и протокол](README.md) · [Все показатели в CSV](curves.csv) · [Графики](curves.svg)\n\nЖирным отмечен масштаб с лучшей валидацией на исходном разбиении. Нажатие на масштаб открывает замер, на число спайков открывает счётчик. Доля срабатываний считается по всем нейронам за все такты. Время измерено отдельно от подсчёта, поэтому спайки в секунду являются оценкой.\n");
    let mut groups = vec![];
    for (task, title) in TASKS {
        let rows = parse(task, &mut csv);
        table(&mut md, title, task, &rows);
        groups.push((task, title, rows));
    }
    for (file, data) in [
        ("curves.csv", csv),
        ("measurements.md", md),
        ("curves.svg", chart(&groups)),
    ] {
        fs::write(Path::new(BASE).join(file), data).unwrap();
    }
}
