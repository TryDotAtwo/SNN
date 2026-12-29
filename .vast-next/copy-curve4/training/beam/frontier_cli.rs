mod frontier_replay;
mod puzzle;

use std::error::Error;
use std::io;
use std::path::Path;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [mode, panel, output] if mode == "capture" => {
            frontier_replay::capture(Path::new(panel), Path::new(output))
        }
        [mode, scores, column] if mode == "summarize" => {
            frontier_replay::summarize(Path::new(scores), column, io::stdout().lock())
        }
        _ => Err(
            "usage: frontier_cli capture PANEL.csv OUTPUT.csv | summarize SCORED.csv SCORE_COLUMN"
                .into(),
        ),
    }
}
