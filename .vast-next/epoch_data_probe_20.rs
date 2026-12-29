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
    let six_epochs = epoch_data::training_roots(&distances, 192, 6).unwrap();
    let manifest = epoch_data::training_roots(&distances, 192, 20).unwrap();
    for (original, extended) in six_epochs.iter().zip(&manifest) {
        assert!(original.iter().zip(extended).all(|(a, b)| a.state == b.state && a.distance == b.distance));
    }
    let pool_counts = [14u8, 15, 16].map(|d| distances.histogram()[d as usize] - held_out.iter().filter(|&&state| distances.get(state) == d).count());
    println!("eligible starts at d14/15/16={pool_counts:?}; first six epochs are identical");
    let mut seen = HashSet::new();
    assert_eq!(manifest.len(), 20);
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

