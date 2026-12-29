// Walk-length witnesses only. All scored parents are unique across epochs.
// Short prefixes remain useful for labels even after exhausting shallow shells.
pub fn panel(seed: u64) -> (Vec<Task>, Vec<Task>) {
    let cache = format!("out/panel-{MOVES}-{seed}.bin");
    const VALID: usize = 80;
    const TEST: usize = 300;
    if let Ok(blob) = std::fs::read(&cache) {
        let all = blob.chunks_exact(GOAL.len()+1).map(|r| Task{
            state:r[1..].try_into().unwrap(),depth:r[0] as usize
        }).collect::<Vec<_>>();
        assert_eq!(all.len(),4*(VALID+TEST));
        return (all[..4*VALID].to_vec(),all[4*VALID..].to_vec());
    }
    let mut rng = WalkRng(seed ^ 0x77624a59d73be914);
    let near = ball(GOAL,3);
    let mut taken = HashSet::new();
    let mut bytes = vec![];
    let mut split = |n| {
        let mut v=vec![];
        for depth in 4..=7 {
            for _ in 0..n { loop {
                let state = rng.walk(depth).last().unwrap();
                if taken.contains(&state) || moves(state).any(|(_,s)|taken.contains(&s)) ||
                    !near.is_disjoint(&ball(state,depth-4)) {continue;}
                taken.insert(state);
                taken.extend(moves(state).map(|(_,s)|s));
                v.push(Task{state,depth});
                bytes.push(depth as u8);
                bytes.extend(state);
                break;
            }}
        }
        v
    };
    let pair=(split(VALID),split(TEST));
    std::fs::write(&cache,bytes).unwrap();
    pair
}

pub fn samples(seed:u64, walks:usize, max_depth:usize, held:&[Task])->Vec<Sample>{
    walk_stream(seed,walks,max_depth,held).next().unwrap()
}

#[derive(Clone,Debug)]
pub struct Sample{
    pub board:State, pub label:f32, pub targets:[Option<f32>;MOVES]
}

pub fn walk_stream(seed:u64, walks:usize, length:usize, held:&[Task])->impl Iterator<Item=Vec<Sample>>{
    let mut rng=WalkRng(seed^0x4291288116d7f317);
    let mut excluded=HashSet::from([GOAL]);
    for task in held{
        excluded.insert(task.state);
        excluded.extend(moves(task.state).map(|(_,s)|s));
    }
    let mut scored=HashSet::new();
    let mut epoch=0;
    std::iter::repeat_with(move || {
        epoch+=1;
        let mut witnesses=HashMap::from([(GOAL,0usize)]);
        let mut data=Vec::with_capacity(walks*length);
        let mut hist=[0;21];
        let mut fingerprint=0xcbf29ce484222325u64;
        for _ in 0..walks {
            let mut path=Vec::with_capacity(20);
            'draw: loop {
                path.clear();
                let mut run=0;
                for s in rng.walk(20) {
                    if excluded.contains(&s) || path.contains(&s) {continue 'draw;}
                    path.push(s);
                    if scored.contains(&s){run=0;}else{run+=1;}
                    if run==length { break 'draw; }
                }
            }
            for (i,&b) in path.iter().enumerate(){
                let entry=witnesses.entry(b).or_insert(i+1);
                *entry=(*entry).min(i+1);
            }
            for &b in &path[path.len()-length..] {
                assert!(scored.insert(b));
                data.push(b);
            }
        }
        let rows=data.into_iter().map(|board|{
            let mut targets=[None;MOVES];
            for (a,child) in moves(board){targets[a as usize]=witnesses.get(&child).map(|&x|x as f32);}
            hist[witnesses[&board]]+=1;
            for b in board {fingerprint=(fingerprint^b as u64).wrapping_mul(0x100000001b3);}
            Sample{board,label:witnesses[&board] as f32,targets}
        }).collect();
        println!("fresh_epoch={epoch} unique_total={} order={fingerprint:016x} label_hist={hist:?}",scored.len());
        rows
    })
}
