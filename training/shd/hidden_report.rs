//! rustc --edition 2021 training/shd/hidden_report.rs. Run from project root.
use std::{collections::BTreeMap, fmt::Write, fs};
const ROOT: &str = "results/events/hidden_ring";
const N: [usize; 7] = [1, 4, 16, 64, 256, 998, 1024];
const M: [&str; 6] = ["SNN", "SNNhalf", "FiTS", "LIF", "GRU", "Transformer"];
const LABEL: [&str; 6] = ["SNN", "½ SNN", "FiTS", "LIF", "GRU", "Трансформер"];
const COLOR: [&str; 6] = [
    "#b62612", "#bd5616", "#107263", "#93621b", "#4a54a7", "#146299",
];
fn nu(x: &str) -> f64 {
    x.parse().unwrap()
}
fn fmt(x: f64, d: usize) -> String {
    format!("{x:.d$}").replace('.', ",")
}
fn main() {
    let mut all = BTreeMap::new();
    let mut csv = String::new();
    let mut curves =
        "instance,streams,model,epoch,seconds,val_r2_1,val_r2_3,rmse1,rmse3\n".to_owned();
    for n in N {
        let id = if [1024, 1, 16, 256].contains(&n) {
            66470614
        } else {
            66470704
        };
        for (i, m) in M.iter().enumerate() {
            for mask in [false, true] {
                if mask && (n != 998 || i == 1) {
                    continue;
                }
                let stem = format!("{ROOT}/{id}/out/{n}_{m}{}", if mask { "_last" } else { "" });
                let text = fs::read_to_string(format!("{stem}.csv")).unwrap();
                let mut lines = text.lines();
                let first = lines.next().unwrap();
                if csv.is_empty() {
                    writeln!(csv, "instance,{first}").unwrap();
                }
                let row = lines.next().unwrap();
                writeln!(csv, "{id},{row}").unwrap();
                let a: Vec<_> = row.split(',').collect();
                all.insert(
                    (n, i, mask),
                    [nu(a[4]), nu(a[5]), nu(a[8]), nu(a[10]), nu(a[2])],
                );
                for row in fs::read_to_string(format!("{stem}.curve"))
                    .unwrap()
                    .lines()
                    .skip(1)
                {
                    writeln!(curves, "{id},{n},{},{row}", a[1]).unwrap();
                }
            }
        }
    }
    let mut html = String::from(
        r#"<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Число нейронов и память · SNN</title>
<style>body{font:16px/1.48 system-ui,sans-serif;color:#172b41;background:#fafbfc;max-width:1000px;margin:38px auto;padding:0 4%}h1{font-size:clamp(25px,4vw,40px);line-height:1.1;letter-spacing:-.03em;margin:12px 0}h2{font-size:22px;letter-spacing:-.015em;margin:30px 0 4px}p{max-width:83ch;margin:8px 0 18px}small,footer{color:#48607a}input{opacity:0;position:absolute}label{display:inline-block;background:white;padding:6px 12px;border-radius:6px;margin:0 3px 6px 0;cursor:pointer;border:1px solid #ccd4df}input:checked+label{background:#153653;color:white}input:focus-visible+label{outline:2px solid #2993df}section{display:none}#a:checked~.a,#b:checked~.b,#c:checked~.c,#d:checked~.d{display:block}
.scroll{overflow-x:auto}table{width:100%;font-size:15px;border-collapse:collapse;text-align:right;background:white;font-variant-numeric:tabular-nums}th,td{padding:8px 10px;white-space:nowrap;border-bottom:1px solid #e2e7ed}th:first-child,td:first-child{text-align:left}tr:hover{background:#edf5fe}th{background:#edf1f5}.hot{color:#ad2718;font-weight:650}svg{width:100%;min-width:570px;font:14px system-ui;fill:#43576f}b{display:inline-block;margin-right:20px}circle:hover{stroke:#152f43;stroke-width:2;r:6}a{color:#14598e}footer{margin-top:24px;padding-top:20px;border-top:1px solid #ccd4df}</style>
<small>RTX 3070 · 47 обучений с нуля · 16 эпох · один seed</small>
<h1>Помогает ли миллион нейронов<br>предсказывать систему с памятью?</h1>
<p>У каждого узла свои параметры и скрытая задержка. Сеть получает 16 наблюдений. Цель — предсказать каждый узел через один и три шага. В варианте ½ SNN спайки может выдавать половина нейронов. Время относится к исходному ядру с маской.</p>
<input id=a type=radio name=m checked><label for=a>R² через шаг</label><input id=b type=radio name=m><label for=b>R² через 3 шага</label><input id=c type=radio name=m><label for=c>Инференс, мкс</label><input id=d type=radio name=m><label for=d>Обучение, с</label><p>"#,
    );
    for i in 0..6 {
        write!(
            html,
            "<b style='color:{}'>{} {}</b>",
            COLOR[i],
            if i == 1 { "┄" } else { "●" },
            LABEL[i]
        )
        .unwrap();
    }
    html.push_str("</p>");
    for (k, sel) in ['a', 'b', 'c', 'd'].iter().enumerate() {
        let decimals = if k < 2 { 4 } else { 2 };
        let mut lo = 0f64;
        let mut hi = 0f64;
        for ((_, _, mask), r) in &all {
            if !mask {
                lo = lo.min(r[k]);
                hi = hi.max(r[k]);
            }
        }
        let range = if k < 2 {
            0.1
        } else if k == 2 {
            20.
        } else {
            5.
        };
        lo = (lo / range).floor() * range;
        hi = (hi / range).ceil() * range;
        let x = |i: usize| 70 + i * 122;
        let y = |v: f64| 300. - 276. * (v - lo) / (hi - lo);
        write!(html,"<section class={sel}><div class=scroll><svg viewBox='0 0 856 342' role=img aria-label='Качество и время по числу потоков'>").unwrap();
        for j in 0..=5 {
            let v = lo + (hi - lo) * j as f64 / 5.;
            write!(html,"<path d='M51 {}H826' stroke='#d7dfe8'/><text x='42' y='{}' text-anchor='end'>{}</text>",y(v),y(v)+4.,fmt(v,if k<2{2}else{0})).unwrap();
        }
        for (i, n) in N.iter().enumerate() {
            write!(
                html,
                "<text x='{}' y='326' text-anchor='middle'>{n}</text>",
                x(i)
            )
            .unwrap();
        }
        for i in (0..6).rev() {
            let mut path = String::new();
            let mut circles = String::new();
            for (j, n) in N.into_iter().enumerate() {
                let v = all[&(n, i, false)][k];
                let yy = y(v);
                let xx = x(j);
                write!(path, "{xx},{yy:.2} ").unwrap();
                write!(circles,"<circle fill='{}' cx='{xx}' cy='{yy:.2}' r='3.8'><title>{} · {n} потоков · {}</title></circle>",COLOR[i],LABEL[i],fmt(v,decimals)).unwrap();
            }
            write!(
                html,
                "<polyline points='{path}' stroke='{}' stroke-width='{}' {} fill='none'/>{circles}",
                COLOR[i],
                if i < 2 { 3.1 } else { 2.2 },
                if i == 1 { "stroke-dasharray='6 4'" } else { "" }
            )
            .unwrap();
        }
        html.push_str("</svg><table><tr><th>Потоков</th>");
        for m in LABEL {
            write!(html, "<th>{m}</th>").unwrap();
        }
        html.push_str("</tr>");
        for n in N {
            write!(html, "<tr><td>{n}</td>").unwrap();
            for i in 0..6 {
                write!(html, "<td>{}</td>", fmt(all[&(n, i, false)][k], decimals)).unwrap();
            }
            html.push_str("</tr>");
        }
        html.push_str("</table></div></section>");
    }
    html.push_str("<small>Размеры кольца идут по порядку с равными промежутками. Для каждого размера все модели измерены на одной карте. Инференс включает декодер и усреднён по 256 запросам на всё кольцо.</small>
<h2>Вклад активных нейронов</h2><p>Разность R² полной SNN и версии с половиной активных нейронов. Положительный результат означает выигрыш полной сети. Отключение модулей меняет и доступные пути передачи спайков.</p><div class=scroll><table><tr><th>Потоков</th><th>Δ R² через шаг</th><th>Δ R² через 3 шага</th><th>λ на контрольной траектории</th></tr>");
    let mut diff = String::from("streams,full_1,half_1,delta_1,full_3,half_3,delta_3,lambda\n");
    for n in N {
        let a = all[&(n, 0, false)];
        let b = all[&(n, 1, false)];
        writeln!(
            diff,
            "{n},{},{},{:.7},{},{},{:.7},{}",
            a[0],
            b[0],
            a[0] - b[0],
            a[1],
            b[1],
            a[1] - b[1],
            a[4]
        )
        .unwrap();
        write!(
            html,
            "<tr><td>{n}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
            fmt(a[0] - b[0], 4),
            fmt(a[1] - b[1], 4),
            fmt(a[4], 4)
        )
        .unwrap();
    }
    html.push_str("</table></div><h2>Вклад истории на 998 потоках</h2><p>Для каждой архитектуры отдельно обучена модель, получающая только последнее состояние. На первых 15 шагах у неё фиксированный вход 0,5. В таблице показан R².</p><div class=scroll><table><tr><th>Модель</th><th>Шаг +1<br>16 отсчётов</th><th>Шаг +1<br>1 отсчёт</th><th>Разница</th><th>Шаг +3<br>16 отсчётов</th><th>Шаг +3<br>1 отсчёт</th><th>Разница</th></tr>");
    for i in [0, 2, 3, 4, 5] {
        let a = all[&(998, i, false)];
        let b = all[&(998, i, true)];
        write!(html, "<tr><td>{}</td>", LABEL[i]).unwrap();
        for k in 0..2 {
            write!(
                html,
                "<td>{}</td><td>{}</td><td class=hot>{}</td>",
                fmt(a[k], 4),
                fmt(b[k], 4),
                fmt(a[k] - b[k], 4)
            )
            .unwrap();
        }
        html.push_str("</tr>");
    }
    html.push_str("</table></div><footer><a href='README.md'>Методика и выводы</a> · <a href='tasks.md'>Задачи на ёмкость</a> · <a href='test.csv'>Тест</a> · <a href='curves.csv'>Все эпохи</a> · <a href='capacity.csv'>Число нейронов</a></footer></html>");
    for (file, s) in [
        ("test.csv", csv),
        ("curves.csv", curves),
        ("capacity.csv", diff),
        ("index.html", html),
    ] {
        fs::write(format!("{ROOT}/{file}"), s).unwrap();
    }
}
