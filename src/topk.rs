use std::collections::BinaryHeap;

pub(crate) struct TopK<D: Ord + Copy> {
    heap: BinaryHeap<(D, u32)>,
    k: usize,
}

impl<D: Ord + Copy> TopK<D> {
    pub(crate) fn new(k: usize) -> Self {
        Self {
            heap: BinaryHeap::with_capacity(k),
            k,
        }
    }

    pub(crate) fn push(&mut self, dist: D, id: u32) {
        if self.heap.len() < self.k {
            self.heap.push((dist, id));
        } else if dist < self.heap.peek().unwrap().0 {
            self.heap.pop();
            self.heap.push((dist, id));
        }
    }

    pub(crate) fn into_sorted(self, to_f32: fn(D) -> f32) -> Vec<(u32, f32)> {
        let mut results: Vec<_> = self
            .heap
            .into_vec()
            .into_iter()
            .map(|(d, id)| (id, to_f32(d)))
            .collect();
        results.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        results
    }
}
