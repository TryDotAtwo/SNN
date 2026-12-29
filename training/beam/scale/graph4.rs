// CayleyPy rubik_cube_htm(4). U F R B L D row-major. A turn of one
// of 12 individual layers costs one step, including its inverse or half.
pub type State = [u8; 96];
pub const MOVES: usize = 36;
pub const GOAL: State = {
    let mut g = [0; 96];
    let mut i = 0;
    while i < 96 {
        g[i] = (i / 16) as u8;
        i += 1;
    }
    g
};
fn tables() -> [[u8; 96]; MOVES] {
    let id: State = std::array::from_fn(|i| i as u8);
    let mut out = [id; MOVES];
    let pos = |f: usize, r: usize, c: usize| 16 * f + 4 * r + c;
    for layer in 0..12 {
        let axis = layer / 4;
        let s = layer % 4;
        let mut p = id;
        for i in 0..4 {
            let ring = match axis {
                0 => [
                    pos(4, 3 - i, 3 - s),
                    pos(5, s, 3 - i),
                    pos(2, i, s),
                    pos(0, 3 - s, i),
                ],
                1 => [
                    pos(0, i, s),
                    pos(1, i, s),
                    pos(5, i, s),
                    pos(3, 3 - i, 3 - s),
                ],
                _ => [
                    pos(1, 3 - s, i),
                    pos(4, 3 - s, i),
                    pos(3, 3 - s, i),
                    pos(2, 3 - s, i),
                ],
            };
            for j in 0..4 {
                p[ring[j]] = ring[(j + 1) % 4] as u8;
            }
        }
        if s == 0 || s == 3 {
            let face = [[1, 3], [4, 2], [5, 0]][axis][s / 3];
            let rev = if axis == 1 { s == 3 } else { s == 0 };
            for r in 0..4 {
                for c in 0..4 {
                    p[pos(face, r, c)] = if rev {
                        pos(face, 3 - c, r)
                    } else {
                        pos(face, c, 3 - r)
                    } as u8;
                }
            }
        }
        let mut inv = id;
        for (i, &j) in p.iter().enumerate() {
            inv[j as usize] = i as u8;
        }
        assert!(p
            .iter()
            .enumerate()
            .all(|(i, &j)| inv[j as usize] as usize == i));
        out[layer * 3] = p;
        out[layer * 3 + 1] = inv;
        out[layer * 3 + 2] = p.map(|i| p[i as usize]);
        assert_eq!(
            out[layer * 3 + 2].map(|i| out[layer * 3 + 2][i as usize]),
            id
        );
    }
    out
}
#[inline]
pub fn apply_move(board: State, action: u8) -> State {
    static PERM: std::sync::OnceLock<[[u8; 96]; MOVES]> = std::sync::OnceLock::new();
    PERM.get_or_init(tables)[action as usize].map(|i| board[i as usize])
}
