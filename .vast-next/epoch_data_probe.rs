#[path="../training/beam/puzzle.rs"] mod puzzle;
#[path="../training/beam/epoch_data.rs"] mod epoch_data;
use puzzle::{dataset, Distances, Split};
use std::collections::HashSet;

fn main() {
    let distances = Distances::new();
    let original = dataset(&distances);
    let original_training: Vec<_> = original.iter().filter(|p| p.split == Split::Train).map(|p| p.state).collect();
    let held_out = original.iter().filter(|p| p.split != Split::Train).flat_map(|p| {
        std::iter::once(p.state).chain(puzzle::moves(p.state).map(|(_, child)| child))
    }).collect::<HashSet<_>>();
    let manifest = epoch_data::training_roots(&distances, 192, 6).unwrap();
    let mut seen = HashSet::new();
    assert_eq!(manifest.len(), 6);
    assert_eq!(manifest[0][..150].iter().map(|p| p.state).collect::<Vec<_>>(), original_training);
    for (index, roots) in manifest.iter().enumerate() {
        assert_eq!(roots.len(), 192);
        let mut strata = [0usize; 3];
        for root in roots {
            assert!(seen.insert(root.state));
            assert!(!held_out.contains(&root.state));
            assert_eq!(distances.get(root.state), root.distance);
            strata[usize::from(root.distance - 14)] += 1;
        }
        assert_eq!(strata, [64,64,64]);
        println!("epoch {} roots={} distances 14/15/16={strata:?}", index + 1, roots.len());
    }
    println!("unique training states={}, reserved holdout union={}", seen.len(), held_out.len());
}
