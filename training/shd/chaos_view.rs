use super::{fs, number, NAMES, ROOT};
use std::fmt::Write;
const COLORS: [&str; 5] = ["#c73620", "#097568", "#976000", "#7052af", "#1656b0"];
const NS: [usize; 7] = [1, 4, 16, 64, 256, 998, 1024];
pub fn render(csv: &str) {
    let data = csv
        .lines()
        .skip(1)
        .map(|s| s.split(',').collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let mut o = String::from(
        r#"<!doctype html><html lang=ru><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>Прогноз на кольце · RTX 3070</title>
<style>
body{max-width:980px;margin:4vh auto;padding:0 4%;font:16px/1.45 system-ui,sans-serif;color:#172e44;background:#fff}
h1{font-size:clamp(23px,4vw,36px);line-height:1.14;letter-spacing:-.025em;margin:.35em 0}p{max-width:83ch}
small,footer{color:#465e74}fieldset{border:none;padding:0;margin:25px 0}input{position:absolute;opacity:0}label{cursor:pointer;display:inline-block;border:1px solid #b8cbd9;border-radius:7px;padding:6px 11px;margin-bottom:6px}
input:checked+label{background:#183d5c;color:white}input:focus-visible+label{outline:3px solid #299fce}
strong{margin-right:19px;white-space:nowrap}.box{overflow:auto}section{display:none}
#a:checked~.a,#b:checked~.b,#c:checked~.c,#d:checked~.d{display:block}
svg{width:100%;min-width:550px;font:14px system-ui;fill:#42566b}circle{stroke-width:1;stroke:white}circle:hover{r:7;stroke:#152d40}
table{width:100%;text-align:right;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:15px}
td,th{padding:7px 10px;border-bottom:1px solid #e1e8ed}td:first-child,th:first-child{text-align:left}tr:hover{background:#edf5fa}
a{color:#1656b0}footer{margin:28px 0}
</style><small>RTX 3070 · 35 обучений · 16 эпох · 1 seed</small>
<h1>Прогноз на кольце связанных систем</h1>
<p>На 998 потоках наша SNN достигла своего лучшего R² за один шаг, 0,381. На всех размерах GRU и трансформер дали более точный прогноз за меньшее время.</p>
<fieldset><input type=radio id=a name=m checked><label for=a>R² через шаг</label>
<input type=radio id=b name=m><label for=b>R² через 3 шага</label>
<input type=radio id=c name=m><label for=c>Прогноз, мкс</label>
<input type=radio id=d name=m><label for=d>Обучение, с</label>
<p>"#,
    );
    let mut names = NAMES;
    names[4] = "Трансформер";
    for k in 0..5 {
        write!(
            o,
            "<strong style='color:{}'>● {}</strong>",
            COLORS[k], names[k]
        )
        .unwrap();
    }
    o.push_str("</p>");
    for (sel, col, unit, y0, y1, steps) in [
        ('a', 4, "R² на тесте", 0., 1., 5),
        ('b', 5, "R² на тесте", -0.2, 1., 6),
        ('c', 8, "Микросекунд на весь набор", 0., 140., 7),
        ('d', 10, "Секунд за 16 эпох на GPU", 0., 35., 7),
    ] {
        write!(o,"<section class={sel}><div class=box><svg viewBox='0 0 870 366' role=img aria-label='{unit}'><text x='58' y='17'>{unit}</text>").unwrap();
        let x = |i: usize| 74 + i * 124;
        let y = |v: f64| 318. - 282. * (v - y0) / (y1 - y0);
        for j in 0..=steps {
            let v = y0 + (y1 - y0) * j as f64 / steps as f64;
            let line = y(v);
            let label = if col <= 5 {
                format!("{v:.1}").replace('.', ",")
            } else {
                format!("{v:.0}")
            };
            write!(o,"<path d='M54 {line}H842' stroke='#dbe4eb'/><text x='42' y='{}' text-anchor='end'>{label}</text>",line+5.).unwrap();
        }
        if col == 4 {
            write!(
                o,
                "<path d='M54 {}H842' stroke='#506779' stroke-dasharray='4 6'/>",
                y(0.90)
            )
            .unwrap();
        }
        for (i, n) in NS.iter().enumerate() {
            write!(
                o,
                "<text x='{}' y='343' text-anchor='middle'>{n}</text>",
                x(i)
            )
            .unwrap();
        }
        for k in (0..5).rev() {
            let c = COLORS[k];
            let mut path = String::new();
            let mut pts = String::new();
            for (i, n) in NS.iter().enumerate() {
                let v = number(data[i * 5 + k][col]);
                let (xx, yy) = (x(i), y(v));
                write!(path, "{xx},{yy:.2} ").unwrap();
                write!(pts,"<circle cx='{xx}' cy='{yy:.2}' r='4' fill='{c}'><title>{} · {n} потоков · {v:.4}</title></circle>",names[k]).unwrap();
            }
            write!(
                o,
                "<polyline points='{path}' fill='none' stroke='{c}' stroke-width='{}'/>{pts}",
                if k == 0 { 3.3 } else { 2.1 }
            )
            .unwrap();
        }
        o.push_str("</svg></div><div class=box><table><tr><th>Потоков</th>");
        for m in names {
            write!(o, "<th>{m}</th>").unwrap();
        }
        o.push_str("</tr>");
        for (i, n) in NS.iter().enumerate() {
            write!(o, "<tr><td>{n}</td>").unwrap();
            for k in 0..5 {
                let v = number(data[i * 5 + k][col]);
                let s = if col <= 5 {
                    format!("{v:.4}")
                } else {
                    format!("{v:.2}")
                };
                write!(o, "<td>{}</td>", s.replace('.', ",")).unwrap();
            }
            o.push_str("</tr>");
        }
        o.push_str("</table></div></section>");
    }
    o.push_str("</fieldset><footer>Размеры кольца расположены равномерно по порядку. Для каждой точки все пять моделей работали на одной физической карте. Пунктир обозначает порог R² = 0,90 для прогноза на шаг. Время инференса усреднено по 256 тестовым траекториям.<p><a href='test.csv'>Тест</a> · <a href='curves.csv'>Валидация по эпохам</a> · <a href='README.md'>Методика и ограничения</a></p></footer></html>");
    fs::write(format!("{ROOT}/index.html"), o).unwrap();
}
