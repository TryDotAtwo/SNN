//! A static report that can be opened offline. Each row links the two
//! predictions by start index, without a search-time distance label.
use std::{fmt::Write, fs};
const D: &str = "results/beam/scale";
fn rows(name: &str) -> Vec<Vec<String>> {
    fs::read_to_string(format!("{D}/{name}.csv"))
        .unwrap()
        .lines()
        .skip(1)
        .map(|r| r.split(',').map(str::to_owned).collect())
        .collect()
}
fn pc(n: &str) -> String {
    format!("{}%", n.parse::<u32>().unwrap() * 2)
}
fn main() {
    let a = rows("success");
    let b = rows("starts");
    let mut s = String::from(
        r##"<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Когда луч находит решение</title>
<style>
*{box-sizing:border-box}body{font:16px/1.45 "Segoe UI",Arial,sans-serif;background:#f4f7fa;color:#16304a;margin:0}main{max-width:1180px;margin:0 auto;padding:34px 20px 80px}h1{font-size:clamp(30px,4vw,44px);letter-spacing:-.04em;margin:8px 0}h2{margin:40px 0 8px}h3{margin:8px 0 20px}
small,p,footer{color:#52677a}p{max-width:930px}small{font-weight:600;letter-spacing:1px}
section{padding:16px;border:1px solid #d9e1e8;background:white;border-radius:15px;margin:16px 0 24px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap;font-size:15px}th,td{padding:8px;text-align:center;border-bottom:1px solid #e4eaf1}th{font-weight:600}th:first-child,td:first-child{text-align:left}td:nth-child(even),.snn{background:#eff8f7;color:#006861}td:nth-child(odd):not(:first-child),.tr{background:#fff6ef;color:#a7420e}td.win{font-weight:700}tr:hover{outline:1px solid #768da3}a{color:#15597b;text-underline-offset:3px}nav{display:flex;flex-wrap:wrap;gap:12px 22px}summary{cursor:pointer;padding:10px 0;color:#15597b}.case{display:inline-block;border-radius:4px;background:#dcece9;padding:1px 9px;font-weight:600}td.negative{color:#8493a2!important;background:white!important}.cases td{padding:3px 14px}img{max-width:100%}.chart svg{display:block;width:100%;height:auto}.note{padding:12px 14px;border-left:4px solid #187872;background:#e6f4f3}
</style><main>
<small>КУБИК РУБИКА &nbsp; / &nbsp; RTX 4090 &nbsp; / &nbsp; 128 УРОВНЕЙ</small>
<h1>Когда луч находит решение</h1>
<p>В каждой группе 50 стартов. Доля успеха учитывает любой путь до цели. Каждый найденный путь проверен применением ходов. Жирным выделена бо́льшая доля при одинаковой ширине.</p>
<nav><a href="#hard">Длинные перемешивания</a><a href="#short">Точные глубины</a><a href="#control">Вторая серия</a><a href="#learn">По эпохам</a><a href="starts.csv">Старт за стартом · CSV</a><a href="paths.csv">Все пути · CSV</a></nav>"##,
    );
    for(series,kind,title,key,desc)in[
      ("fresh","scramble","Длинные перемешивания","hard","За старт берём состояние после последовательности случайных поворотов. Длина этой последовательности задаёт верхнюю границу расстояния. Обе модели обучены 24 эпохи."),
      ("fresh","exact","Короткие старты с известным оптимумом","short","Длины кратчайших путей проверены двусторонним BFS. Поиск работает без подсказок BFS. Использованы те же модели 24-й эпохи."),
      ("fixed","exact","Вторая серия · 48 эпох с нуля","control","По 512 новых позиций на каждой длине от 4 до 11 за эпоху. Отдельные тестовые старты, ширина 8. В первой серии данных вдвое больше.") ]{
      write!(s,"<h2 id='{key}'>{title}</h2><p>{desc}</p>").unwrap();
      for size in ["3","4"]{
        let widths=if series=="fresh"{&["8","32","128","256"][..]}else{&["8"][..]};
        let mut head=String::new();let mut models=String::new();
        for w in widths{write!(head,"<th colspan='2'>Луч {w}</th>").unwrap();models+="<th class='snn'>SNN</th><th class='tr'>Трансформер</th>";}
        let caption=if kind=="exact"{"До цели"}else{"Перемешивание"};
        write!(s,"<section><h3>{size}×{size}×{size}</h3><div class='scroll'><table><thead><tr><th rowspan='2'>{caption}</th>{head}</tr><tr>{models}</tr></thead><tbody>").unwrap();
        let mut more=String::new();
        for len in if kind=="scramble"{["10","15","25","50"]}else{["4","5","6","7"]}{
          let same=|r:&&Vec<String>|r[0]==series&&r[1]==size&&r[2]==kind&&r[3]==len;
          write!(s,"<tr><td>{len}</td>").unwrap();
          for r in a.iter().filter(same){
             assert_eq!(r[5],"50");
             for (j,k) in [(6,7),(7,6)]{
                let class=if r[j].parse::<u32>().unwrap()>r[k].parse().unwrap(){"win"}else{""};
                write!(s,"<td class='{class}' title='{} из 50, среднее время {} мс'>{}</td>",r[j],r[j+6],pc(&r[j])).unwrap();
             }
          }
          s+="</tr>";
          write!(more,"<details><summary>{caption} · {len} · показать каждый старт</summary><div class='scroll'><table class='cases'><tr><th rowspan='2'>ID старта</th>{head}</tr><tr>{models}</tr>").unwrap();
          for r in b.iter().filter(same){
            write!(more,"<tr><td title='{}'>{:03}</td>",r[5],r[4].parse::<usize>().unwrap()).unwrap();
            for f in &r[7..7+widths.len()*2]{more+=if f=="1"{"<td>Да</td>"}else{"<td class='negative'>Нет</td>"};}
            more+="</tr>";
          }
          more+="</table></div></details>";
        }
        write!(s,"</tbody></table></div>{more}</section>").unwrap();
      }
    }
    s += "<div id='learn' class='chart'>";
    s += &fs::read_to_string(format!("{D}/epochs.svg")).unwrap();
    s+="</div><footer>Один общий seed. Время в подсказках включает неудачные попытки. Для отдельного старта идентификатор уникален внутри серии, размера и вида теста. Обе модели оценивают все ходы родителя. SNN получает старт и последующие повороты, трансформер видит каждую текущую позицию целиком.</footer></main></html>";
    fs::write(format!("{D}/index.html"), s).unwrap();
}
