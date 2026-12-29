// rustc --edition=2021 -O training/shd/expanded_report.rs -o expanded_report
// Run from the repository root. All measurements are from the real test sets.
use std::{collections::BTreeMap, fmt::Write as _, fs, path::Path};
type Fields = BTreeMap<String, String>;
const TASKS: [(&str, &str, &str); 5] = [
    ("speech", "SHD", "A"),
    ("ntid", "N-TIDIGITS18", "C"),
    ("gesture", "DVS Gesture", "A"),
    ("nmnist", "N-MNIST", "B"),
    ("har", "UCI HAR", "A"),
];
const NETS: [(&str, &str); 5] = [
    ("native", "Полная SNN"),
    ("fits", "FiTS"),
    ("lif", "LIF × 2"),
    ("alif", "ALIF × 2"),
    ("lif1", "LIF × 1"),
];
const ROOT: &str = "results/events/expanded";
fn input(p: &str) -> String {
    fs::read_to_string(p).unwrap_or_else(|e| panic!("{p} {e}"))
}
fn fields(p: &str) -> Fields {
    let text = input(p);
    text.lines()
        .filter_map(|s| s.split_once('='))
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}
fn row(p: &str) -> Fields {
    let text = input(p);
    let mut lines = text.lines();
    let header = lines.next().unwrap();
    let row = lines.next().unwrap();
    header
        .split(',')
        .zip(row.split(','))
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}
fn number(f: &Fields, k: &str) -> f64 {
    f[k].parse().unwrap()
}
struct Run {
    name: &'static str,
    key: &'static str,
    acc: f64,
    valid: f64,
    best: u32,
    epochs: u32,
    n: u32,
    params: u32,
    clips: f64,
    p50: f64,
    p95: f64,
    spikes: f64,
    spikes_sec: f64,
    updates: f64,
    active: f64,
    train: f64,
    device: &'static str,
    truth: u32,
    samples: u32,
    train_n: u32,
    valid_n: u32,
    census_acc: f64,
    correct_sec: f64,
}
fn read(task: &str, host: &str, key: &'static str, name: &'static str, csv: &mut String) -> Run {
    let base = format!("{ROOT}/{task}/out");
    let result = format!("{base}/{key}-test");
    let b = row(&format!("{result}/benchmark.csv"));
    let a = row(&format!("{result}/activity.csv"));
    let diag = fields(&format!("{result}.log"));
    let old = matches!(task, "speech" | "gesture") && matches!(key, "native" | "fits");
    let dir = if old {
        format!("results/events/paired_4090/{task}/out/{key}")
    } else {
        format!("{base}/{key}")
    };
    let h = fields(&format!("{dir}/summary.txt"));
    let device = if old { "4090" } else { "3070" };
    let x = |k: &str| number(&b, k);
    let t = |k: &str| number(&h, k);
    let samples = x("samples") as u32;
    let n = x("neurons") as u32;
    let total = a["hidden_spikes"].parse::<u64>().unwrap();
    let clips = x("examples_per_second");
    let spikes = total as f64 / f64::from(samples);
    let active = spikes / x("neuron_updates_per_example");
    let train = t("train_samples") * t("epochs") / t("training_seconds");
    let acc = x("accuracy");
    let truth = (acc * samples as f64).round() as u32;
    let census_acc = number(&diag, "activity_pass_accuracy");
    let updates = x("end_to_end_neuron_updates_per_second");
    let params = t("parameters") as u32;
    assert_eq!(a["samples"], b["samples"]);
    assert_eq!(b["neurons"], h["hidden"]);
    assert!(active > 0. && active <= 1.);
    let r = Run {
        name,
        key,
        acc,
        valid: t("best_validation_accuracy"),
        best: t("best_epoch") as u32,
        epochs: t("epochs") as u32,
        n,
        params,
        clips,
        p50: x("wall_ms_p50") * 1000.,
        p95: x("wall_ms_p95") * 1000.,
        spikes,
        spikes_sec: spikes * clips,
        updates,
        active,
        train,
        device,
        truth,
        samples,
        train_n: t("train_samples") as u32,
        valid_n: t("validation_samples") as u32,
        census_acc,
        correct_sec: clips * acc,
    };
    let values = vec![
        task.to_string(),
        key.to_string(),
        name.to_string(),
        host.to_string(),
        "3070".to_string(),
        device.to_string(),
        h["seed"].clone(),
        h["classes"].clone(),
        h["train_samples"].clone(),
        h["validation_samples"].clone(),
        samples.to_string(),
        h["epochs"].clone(),
        h["best_epoch"].clone(),
        h["best_validation_accuracy"].clone(),
        truth.to_string(),
        b["accuracy"].clone(),
        b["loss"].clone(),
        b["neurons"].clone(),
        params.to_string(),
        (u64::from(params) * 4).to_string(),
        b["ticks"].clone(),
        b["batch"].clone(),
        b["warmup"].clone(),
        b["examples_per_second"].clone(),
        format!("{:.3}", r.correct_sec),
        format!("{:.3}", r.p50),
        format!("{:.3}", r.p95),
        format!("{:.0}", clips * f64::from(n)),
        b["end_to_end_neuron_updates_per_second"].clone(),
        total.to_string(),
        a["first_layer"].clone(),
        a["second_layer"].clone(),
        format!("{spikes:.3}"),
        format!("{:.8}", active * 100.),
        format!("{:.0}", r.spikes_sec),
        format!("{census_acc:.8}"),
        h["batch"].clone(),
        h["training_seconds"].clone(),
        format!("{train:.3}"),
        format!("{dir}/weights.f32le"),
        result,
    ];
    writeln!(csv, "{}", values.join(",")).unwrap();
    r
}
const HEADER:&str="task,model,name,host,inference_gpu,training_gpu,seed,classes,train_n,validation_n,test_n,epochs,best_epoch,validation_accuracy,correct,accuracy,loss,hidden_neurons,parameters,fp32_parameter_bytes,ticks,inference_batch,warmup,examples_per_s,correct_examples_per_s,p50_us,p95_us,neuron_windows_per_s,neuron_updates_per_s,measured_spikes_on_test,first_layer_spikes,second_layer_spikes,spikes_per_example,firing_percent,estimated_spikes_per_s,census_pass_accuracy,training_batch,training_seconds,train_examples_per_s,checkpoint,result_path\n";

const STYLE: &str = r###"<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Пять спайковых сетей · RTX 3070</title>
<style>
*{box-sizing:border-box}
body{background:#f3f5f6;color:#16283b;font:15px/1.45 "Segoe UI",system-ui,sans-serif;margin:0 auto;max-width:1270px;padding:32px 28px}
a{color:#15557b;text-underline-offset:3px}header{display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap}
.tag{letter-spacing:.12em;text-transform:uppercase;font-size:12px;font-weight:700;color:#326474}
h1,h2,h3,p{margin:0}h1{font-size:clamp(26px,4vw,42px);line-height:1.16;letter-spacing:-.03em;margin:.45em 0 .3em}
h2{font-size:23px;letter-spacing:-.02em}h3{font-weight:650;font-size:18px}
p{color:#485f6c;max-width:940px;margin:.45em 0 .9em}.lede{font-size:17px}
.top{display:flex;gap:12px;flex-wrap:wrap;margin:24px 0}
.top>div{flex:1;background:#fff;border:1px solid #dfe6ea;border-radius:12px;padding:17px 20px;min-width:235px}
.top b{font-size:27px;display:block;color:#0c665e;line-height:1.25}
.top small{color:#5d7181;font-size:13px}.metric{position:absolute;opacity:0;pointer-events:none}
label{color:#315570;padding:7px 12px;font-weight:600;font-size:14px;border:1px solid #becfd8;border-radius:8px;display:inline-block;cursor:pointer;margin:3px 5px 3px 0}
.metric:checked+label{color:#fff;background:#1b405a;border-color:#1b405a}.metric:focus-visible+label{outline:2px solid #d77b29}
.plots{display:grid;grid-template-columns:repeat(auto-fit,minmax(315px,1fr));gap:14px;margin:13px 0 30px}
.plot,.sheet,.note{background:white;border:1px solid #dfe6ea;border-radius:12px;padding:15px 18px}
.plot h3{margin-bottom:11px}
.bar{display:grid;grid-template-columns:92px 1fr 76px;gap:8px;align-items:center;font-size:13px;font-variant-numeric:tabular-nums;line-height:26px}
.bar strong{font-weight:600;text-align:right}.bar .v{display:none;grid-template-columns:subgrid}
.bar .track{background:#eff3f6;border-radius:2px;overflow:hidden}
.track b{display:block;height:9px;background:#6d8fa6;border-radius:2px}.own .track b{background:#0c857a}.own{color:#075f56;font-weight:650}
#m0:checked~.plots .v0,#m1:checked~.plots .v1,#m2:checked~.plots .v2,#m3:checked~.plots .v3,#m4:checked~.plots .v4,#m5:checked~.plots .v5{display:contents}
.note{background:#e6f0ef;color:#285859}.note p{font-size:14px;color:inherit;margin-bottom:0}.sheet{padding:18px 20px;margin:16px 0}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums;font-size:14px}
th{font-size:12px;color:#486071;font-weight:600;vertical-align:bottom}th,td{padding:8px 9px;border-bottom:1px solid #e1e9ed}
th:first-child,td:first-child{text-align:left}tr:last-child td{border:none}
td a{text-decoration:none;color:inherit;border-bottom:1px dotted #b4bfc3}td a:hover{color:#005696}.own td{background:#ecf7f5}
.sheet p{font-size:13px;margin:4px 0 9px}.fine{font-size:13px;color:#566877}
details{margin-top:10px}summary{cursor:pointer;font-weight:600;color:#226386;font-size:14px}footer{margin:24px 0}
@media(max-width:600px){body{padding:18px 12px}.sheet{padding:12px}.plots{grid-template-columns:1fr}.bar{grid-template-columns:85px 1fr 70px}.top{gap:5px}}
@media print{body{max-width:none;padding:0;font-size:11px}label{display:none}.sheet,.plot{break-inside:avoid}td,th{font-size:10px;padding:5px}.plots{grid-template-columns:repeat(3,1fr)}.bar{grid-template-columns:78px 1fr 58px;font-size:11px}}
</style>
<header><span class="tag">SNN · RTX 3070 / 46 SM · 100 тактов</span><span><a href="comparison.csv">Все метрики в CSV</a>　<a href="README.md">Методика</a></span></header>
<h1>Скорость и точность спайковых сетей</h1>
<p class="lede">Пять моделей с близким числом параметров. Каждая получает один пример за раз. Время включает входное преобразование на GPU, динамику сети, считывание и расчёт метрик. Записи уже находятся на GPU.</p>
"###;
fn num(x: f64, d: usize) -> String {
    let d = if x > 0. && x < 0.001 {
        6
    } else if x > 0. && x < 0.1 {
        4
    } else {
        d
    };
    let s = format!("{x:.d$}");
    let (int, frac) = s.split_once('.').unwrap_or((&s, ""));
    let mut result = String::new();
    for (j, c) in int.char_indices() {
        if j > 0 && (int.len() - j) % 3 == 0 {
            result.push('\u{202f}')
        }
        result.push(c);
    }
    if d > 0 {
        result.push(',');
        result.push_str(frac);
    }
    result
}
fn bars(r: &Run) -> [f64; 6] {
    [
        r.acc * 100.,
        r.clips,
        r.p50,
        r.updates / 1e9,
        r.spikes_sec / 1e6,
        r.active * 100.,
    ]
}
fn plot(html: &mut String, title: &str, runs: &[Run]) {
    write!(html, "<div class=plot><h3>{title}</h3>").unwrap();
    for r in runs {
        let own = if r.key == "native" { " own" } else { "" };
        write!(html, "<div class=\"bar{own}\"><span>{}</span>", r.name).unwrap();
        for (i, x) in bars(r).iter().enumerate() {
            let cap = if i == 0 {
                100.
            } else {
                runs.iter().map(|s| bars(s)[i]).fold(0., f64::max)
            };
            let width = x / cap * 100.;
            let digits = [2, 0, 1, 2, 1, 3][i];
            write!(html,"<span class=\"v v{i}\"><span class=track><b style=\"width:{width:.4}%\"></b></span><strong>{}</strong></span>",num(*x,digits)).unwrap();
        }
        html.push_str("</div>");
    }
    html.push_str("</div>");
}

fn tables(html: &mut String, md: &mut String, task: &str, title: &str, host: &str, runs: &[Run]) {
    let first = &runs[0];
    let splits = format!(
        "Обучение {} · Валидация {} · Тест {} · Эпохи {} · RTX 3070 {host}",
        num(first.train_n as f64, 0),
        num(first.valid_n as f64, 0),
        num(first.samples as f64, 0),
        first.epochs
    );
    write!(html,"<section class=sheet id=\"{task}\"><h2>{title}</h2><p>{splits} · <a href=\"{task}/out/host.txt\">Устройство</a></p>").unwrap();
    writeln!(md,"\n## {title}\n\n{splits}\n\n| Модель | Верно | Точность, % | Примеров/с | p50 / p95, мкс | Спайков/пример | Спайков, млн/с | Активность, % | Обновлений, млрд/с |\n|:--|--:|--:|--:|--:|--:|--:|--:|--:|").unwrap();
    html.push_str("<div class=scroll><table><thead><tr><th>Модель</th><th>Верно</th><th>Точность<br>%</th><th>Примеров<br>в секунду</th><th>p50 / p95<br>мкс</th><th>Спайков<br>на пример</th><th>Спайков<br>млн/с</th><th>Активность<br>%</th><th>Обновлений<br>млрд/с</th></tr></thead><tbody>");
    for r in runs {
        let url = format!("{task}/out/{}-test", r.key);
        let highlight = if r.key == "native" { " class=own" } else { "" };
        let values = [
            format!("{} / {}", r.truth, r.samples),
            num(100. * r.acc, 2),
            num(r.clips, 0),
            format!("{} / {}", num(r.p50, 1), num(r.p95, 1)),
            num(r.spikes, 0),
            num(r.spikes_sec / 1e6, 1),
            num(100. * r.active, 3),
            num(r.updates / 1e9, 2),
        ];
        write!(
            html,
            "<tr{highlight}><td><a href=\"{url}/benchmark.csv\">{}</a></td>",
            r.name
        )
        .unwrap();
        for (j, v) in values.iter().enumerate() {
            if j == 4 {
                write!(html, "<td><a href=\"{url}/activity.csv\">{v}</a></td>").unwrap();
            } else {
                write!(html, "<td>{v}</td>").unwrap();
            }
        }
        html.push_str("</tr>");
        writeln!(
            md,
            "| [{}]({url}/benchmark.csv) | {} |",
            r.name,
            values.join(" | ")
        )
        .unwrap();
    }
    html.push_str("</tbody></table></div><details><summary>Размер, обучение и отдельный проход со счётчиком</summary><div class=scroll><table><thead><tr><th>Модель</th><th>Нейронов</th><th>Параметров</th><th>Лучшая<br>эпоха</th><th>Валидация<br>%</th><th>Обучение<br>GPU</th><th>Обучение<br>примеров/с</th><th>Тест со<br>счётчиком, %</th></tr></thead><tbody>");
    writeln!(md,"\n| Модель | Нейронов | Параметров | Эпоха | Валидация, % | GPU обучения | Обучение, примеров/с | Тест со счётчиком, % |\n|:--|--:|--:|--:|--:|--:|--:|--:|").unwrap();
    for r in runs {
        let dir = if r.device == "4090" {
            format!("../paired_4090/{task}/out/{}", r.key)
        } else {
            format!("{task}/out/{}", r.key)
        };
        let vals = [
            num(r.n as f64, 0),
            num(r.params as f64, 0),
            r.best.to_string(),
            num(100. * r.valid, 2),
            format!("RTX {}", r.device),
            num(r.train, 1),
            num(100. * r.census_acc, 2),
        ];
        write!(
            html,
            "<tr><td><a href=\"{dir}/epochs.csv\">{}</a></td>",
            r.name
        )
        .unwrap();
        for v in &vals {
            write!(html, "<td>{v}</td>").unwrap();
        }
        html.push_str("</tr>");
        writeln!(
            md,
            "| [{}]({dir}/epochs.csv) | {} |",
            r.name,
            vals.join(" | ")
        )
        .unwrap();
    }
    html.push_str("</tbody></table></div></details></section>");
}
fn main() {
    let mut csv = String::from(HEADER);
    let mut md=String::from("# Результаты всех прогонов\n\n[Как читать показатели](README.md) · [Все столбцы CSV](comparison.csv) · [Графики](index.html)\n\nВсе показатели инференса измерены на RTX 3070. Скорость генерации спайков рассчитана по их числу в отдельном проходе. Показатели обучения сравнивайте только в пределах одной карты. Указана точность чекпойнта с лучшей валидацией.\n");
    let mut html = String::from(STYLE);
    let complete: Vec<_> = TASKS
        .into_iter()
        .map(|(task, title, host)| {
            let runs: Vec<Run> = NETS
                .into_iter()
                .map(|(key, name)| read(task, host, key, name, &mut csv))
                .collect();
            (task, title, host, runs)
        })
        .collect();
    let wins = |get: fn(&Run) -> f64| {
        complete
            .iter()
            .filter(|(_, _, _, rs)| rs[1..].iter().all(|r| get(r) < get(&rs[0])))
            .count()
    };
    html.push_str("<div class=top>");
    for (num, label) in [
        (wins(|r| r.acc), "по точности"),
        (wins(|r| r.clips), "по примерам в секунду"),
        (wins(|r| r.updates), "по обновлениям нейронов в секунду"),
    ] {
        write!(
            html,
            "<div><small>Лидерство полной SNN</small><b>{num} из 5 задач</b>{label}</div>"
        )
        .unwrap();
    }
    html.push_str("</div><h2>Сравнение внутри каждой задачи</h2><p>Выберите показатель. Для точности шкала от нуля до 100%. Для остальных шкала от нуля до максимума на этой задаче. Меньшая задержка лучше.</p>");
    for (i, label) in [
        "Точность, %",
        "Примеров/с",
        "p50, мкс",
        "Обновлений, млрд/с",
        "Спайков, млн/с",
        "Активность, %",
    ]
    .iter()
    .enumerate()
    {
        let checked = if i == 0 { " checked" } else { "" };
        write!(html,"<input class=metric type=radio name=metric id=m{i}{checked}><label for=m{i}>{label}</label>").unwrap();
    }
    html.push_str("<div class=plots>");
    for (_, title, _, runs) in &complete {
        plot(&mut html, title, runs);
    }
    html.push_str("<aside class=note><h3>Что измерено</h3><p>Зелёным выделена полная рекуррентная SNN. В ней 1 059 840 нейронов, у двухслойных моделей 7 168. При близком числе параметров это разные объёмы работы.</p><p>Активность показывает, какая доля обновлений завершилась спайком. Спайки в секунду оценены по отдельному подсчёту на полном тесте.</p></aside></div><h2>Измерения</h2><p>Названия моделей открывают исходные CSV. Для каждой задачи все пять вариантов измерены на одной карте. Выбор чекпойнта по валидации, один seed.</p>");
    for (task, title, host, runs) in &complete {
        tables(&mut html, &mut md, task, title, host, runs);
    }
    if Path::new(ROOT)
        .join("har/out/fits-gain4-test/activity.csv")
        .exists()
    {
        let mut diagnostic = String::from(HEADER);
        let base = read("har", "A", "fits", "FiTS", &mut diagnostic);
        let gain = read(
            "har",
            "A",
            "fits-gain4",
            "FiTS с усилением 4",
            &mut diagnostic,
        );
        let diagnostic_text=format!("На UCI HAR у FiTS при исходном масштабе входа второй слой не выдал ни одного спайка. В отдельном обучении с усилением входа в четыре раза точность изменилась с {}% до {}%, скорость с {} до {} примеров/с. Проверка сделана после просмотра исходного результата. В основной таблице сохранены прежние условия.",num(base.acc*100.,2),num(gain.acc*100.,2),num(base.clips,0),num(gain.clips,0));
        write!(html,"<aside class=note><h3>Почему у FiTS низкая точность на UCI HAR</h3><p>{diagnostic_text} <a href=\"har_gain.csv\">Оба режима в CSV</a>.</p></aside>").unwrap();
        writeln!(md,"\n## Отдельная диагностика чувствительности входа\n\n{diagnostic_text} [Сравнение](har_gain.csv)").unwrap();
        fs::write(Path::new(ROOT).join("har_gain.csv"), diagnostic).unwrap();
    }
    html.push_str("<footer class=fine>Задержки p50 и p95 включают синхронизацию каждого ответа. Скорость в примерах за секунду измерена на серии с общей синхронизацией. Отдельный подсчёт спайков не входит в тайминг. Полные методические ограничения описаны в <a href=\"README.md\">отчёте</a>.</footer></html>");
    for (file, body) in [
        ("comparison.csv", csv),
        ("measurements.md", md),
        ("index.html", html),
    ] {
        fs::write(Path::new(ROOT).join(file), body).unwrap();
    }
}
