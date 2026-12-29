//! Render report CSVs as a local page. No server, scripts or external assets.
use super::{f, n, rows, ROOT};
use std::{fmt::Write, fs};

const TOP: &str = r##"<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Кубики · SNN и трансформер</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;color:#192942;background:#f5f7f8;font:16px/1.5 system-ui,sans-serif;max-width:1190px;padding:24px clamp(12px,4vw,54px) 80px}
header{border-bottom:2px solid #152b44;padding:16px 0 24px}nav{display:flex;flex-wrap:wrap;gap:.5rem 1.25rem;font-size:.9rem}
a{color:#175ea0;text-decoration-thickness:1px;text-underline-offset:3px}h1{font:600 clamp(1.8rem,4.2vw,3.4rem)/1.1 system-ui;letter-spacing:-.04em;margin:.4em 0}
h2{font-size:1.65rem;letter-spacing:-.03em;margin:2em 0 .4em}h3{margin:1.8em 0 .6em}p{max-width:84ch;margin:.6em 0 1em;color:#425369}
.k{letter-spacing:.13em;font-weight:700;color:#256b67;font-size:.77rem;text-transform:uppercase}
.tbl{overflow:auto;background:white;border:1px solid #d8dfe5;border-radius:8px;margin:10px 0 20px}table{border-spacing:0;width:100%;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums;font-size:.88rem}
th,td{padding:10px 13px;border-bottom:1px solid #e7ebef}th{font-weight:600;background:#e9eff4;font-size:.8rem}
td:first-child,th:first-child{text-align:left}td.s{color:#00695e;background:#e7f6f1;font-weight:650}td.t{color:#2459a1;background:#ebf2fc;font-weight:650}
td.none{color:#aab2bd}tr:hover td{background:#fff4ce;color:#2d3644}tr.cut td{border-top:2px solid #b5c2d1}
.tag{display:inline-block;border-radius:4px;background:#ffedb5;padding:1px 6px;font-size:.78rem;color:#634915}
details{border-top:1px solid #d0dae3;padding:10px 0}summary{cursor:pointer;font-weight:600;padding:6px 0}
.starts{max-height:65vh}.starts th{position:sticky;top:0}.starts tr> :first-child{position:sticky;left:0;background:#f1f4f7}.starts th:first-child{z-index:2}
footer{margin-top:38px;border-top:1px solid #ccd5df;padding-top:20px;font-size:.9rem}
</style>
<header><div class=k>Поиск по графу · 128 уровней · seed 1</div>
<h1>SNN и трансформер на кубиках</h1>
<p>По 200 тестовых стартов и 150 валидационных на каждый размер. На 80-й эпохе обе модели проверены с лучами 256 и 1280. Метка «по времени» обозначает сравнение SNN с лучом 256 и трансформера с ближайшим суммарным временем на 200 стартах.</p>
<nav><a href="#c3">3×3×3</a><a href="#c4">4×4×4</a><a href="#fit">Обучение</a><a href="paired.csv">Парные исходы</a><a href="details.csv">Пути и времена</a></nav></header>
"##;
fn table(out: &mut String, header: &str) {
    out.push_str("<div class=tbl><table><thead><tr>");
    for h in header.split('|') {
        write!(out, "<th>{h}</th>").unwrap();
    }
    out.push_str("</tr></thead><tbody>");
}
fn end(out: &mut String) {
    out.push_str("</tbody></table></div>");
}
fn decimal(x: f64) -> String {
    format!("{x:.1}").replace('.', ",")
}
fn cell(value: &str, m: &str) -> String {
    if value.is_empty() {
        "<td class=none>·</td>".to_owned()
    } else {
        let cls = if m == "SNN" { "s" } else { "t" };
        format!("<td class={cls}>{value}</td>")
    }
}
type Row = Vec<String>;
fn starts(out: &mut String, d: &str, p: &str, runs: &[&Row], head: &str) {
    let file = format!("{d}/{p}_starts.csv");
    let data = rows(&format!("{ROOT}/{file}"));
    write!(out,"<details><summary>{head} · {} стартов</summary><p>Номер старта отсчитывается с нуля. В ячейках длина решения. Точка означает, что решение не найдено. Возле модели указаны эпоха и ширина. <a href=\"{file}\">Скачать состояния и времена по каждому старту</a></p><div class=\"tbl starts\"><table><thead><tr><th>ID</th><th>Ходов</th>",data.len()).unwrap();
    for r in runs {
        let m = if r[3] == "SNN" { "SNN" } else { "Тр." };
        write!(out, "<th>{m} {}<br>луч {}</th>", r[2], r[4]).unwrap();
    }
    out.push_str("</tr></thead><tbody>");
    for r in data {
        write!(out, "<tr><td>{}</td><td>{}</td>", r[0], r[1]).unwrap();
        for (a, x) in runs.iter().zip(r[4..].chunks_exact(2)) {
            out.push_str(&cell(&x[0], &a[3]));
        }
        out.push_str("</tr>");
    }
    end(out);
    out.push_str("</details>");
}
pub fn render() {
    let mut out = TOP.to_owned();
    let data = rows(&format!("{ROOT}/search.csv"));
    let pairs = rows(&format!("{ROOT}/paired.csv"));
    let fit = rows(&format!("{ROOT}/training.csv"));
    for d in ["3", "4"] {
        let test = data
            .iter()
            .filter(|r| r[0] == d && r[1] == "test" && r[6] == "all")
            .collect::<Vec<_>>();
        let val = data
            .iter()
            .filter(|r| r[0] == d && r[1] == "val" && r[6] == "all")
            .collect::<Vec<_>>();
        write!(out,"<h2 id=c{d}>{d}×{d}×{d}</h2><p>В четырёх столбцах с числом перемешиваний показано, сколько задач решено из 50. Время включает поиск и обработку фронтира. На 24-й эпохе луч 256 измеряли на RTX 4090. Все остальные строки получены на RTX 3070.</p>").unwrap();
        table(&mut out, "Эпоха|Модель|Луч|RTX|10|15|25|50|Из 200|мс/старт");
        let mut last = "";
        for r in &test {
            let cut = if last != "" && last != r[2] {
                " class=cut"
            } else {
                ""
            };
            last = &r[2];
            let mark = if r[14] == "yes" {
                " <span class=tag>по времени</span>"
            } else {
                ""
            };
            write!(
                out,
                "<tr{cut}><td>{}</td><td>{}{mark}</td><td>{}</td><td>{}</td>",
                r[2], r[3], r[4], r[5]
            )
            .unwrap();
            for x in data.iter().filter(|x| x[..6] == r[..6] && x[6] != "all") {
                write!(out, "<td>{}</td>", x[8]).unwrap();
            }
            out.push_str(&cell(&r[8], &r[3]));
            write!(out, "<td>{}</td></tr>", decimal(f(&r[12]))).unwrap();
        }
        end(&mut out);
        for r in pairs
            .iter()
            .filter(|r| r[0] == d && r[1] == "test" && r[2] == "80" && r[3] == r[4])
        {
            write!(out,"<p>При ширине {} обе модели решили {} задач. Только SNN решила {}, только трансформер — {}. Обе пропустили {}. Поиск с трансформером занял в {} раза меньше времени.</p>",r[3],r[5],r[6],r[7],r[8],decimal(1./f(&r[11]))).unwrap();
        }
        for r in pairs.iter().filter(|r| r[0] == d && r[12] == "yes") {
            write!(out,"<p>При ближайшем времени обе модели решили {} задач. Только SNN решила {}, только трансформер — {}. Обе не справились с {}. На весь тест трансформер потратил {}% времени SNN.</p>",r[5],r[6],r[7],r[8],decimal(f(&r[11])*100.)).unwrap();
        }
        starts(&mut out, d, "test", &test, "Тест по каждому старту");
        out.push_str("<h3>Валидация на длинных перемешиваниях</h3><p>В каждой группе 50 стартов. Луч SNN равен 64, луч трансформера — 320. Время здесь не выравнивалось.</p>");
        table(
            &mut out,
            "Эпоха|SNN 50|75|100|Из 150|Трансформер 50|75|100|Из 150",
        );
        for e in (24..=80).step_by(8) {
            write!(out, "<tr><td>{e}</td>").unwrap();
            for m in ["SNN", "Transformer"] {
                for k in ["50", "75", "100", "all"] {
                    let r = data.iter().find(|r| {
                        r[0] == d && r[1] == "val" && n(&r[2]) == e && r[3] == m && r[6] == k
                    });
                    if let Some(r) = r {
                        if k == "all" {
                            out.push_str(&cell(&r[8], m));
                        } else {
                            write!(out, "<td>{}</td>", r[8]).unwrap();
                        }
                    } else {
                        out.push_str("<td>–</td>");
                    }
                }
            }
            out.push_str("</tr>");
        }
        end(&mut out);
        starts(&mut out, d, "val", &val, "Валидация по каждому старту");
    }
    out.push_str("<h2 id=fit>Обучение на RTX 3070</h2><p>С 25-й по 80-ю эпоху каждая модель получает по 18 720 позиций за эпоху. Длина пути служит диффузионной меткой. RMSE измеряется в ходах на обучении, время охватывает цикл обновления весов. Все эпохи доступны в <a href=\"training.csv\">CSV</a>.</p>");
    table(
        &mut out,
        "Кубик|Модель|Эпох|Сумма, с|Примеров/с|RMSE в начале|RMSE в конце",
    );
    for d in ["3", "4"] {
        for m in ["SNN", "Transformer"] {
            let series = fit
                .iter()
                .filter(|x| x[0] == d && x[2] == m)
                .collect::<Vec<_>>();
            let sec = series.iter().map(|x| f(&x[5])).sum::<f64>();
            let count = series.iter().map(|x| n(&x[3])).sum::<usize>();
            write!(out,"<tr><td>{d}×{d}×{d}</td><td>{m}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>",series.len(),decimal(sec),decimal(count as f64/sec),decimal(f(&series[0][8])),decimal(f(&series.last().unwrap()[8]))).unwrap();
        }
    }
    end(&mut out);
    out.push_str("<footer>Число перемешиваний не определяет кратчайший путь. Успех означает достижение цели за 128 уровней. Порядок действий и время каждого поиска доступны в <a href=\"details.csv\">журнале решений</a>. <a href=\"search.csv\">Сводка</a> · <a href=\"README.md\">Методика и выводы</a></footer></html>");
    fs::write(format!("{ROOT}/index.html"), out).unwrap();
}
