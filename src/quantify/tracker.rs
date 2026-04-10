use crate::consts::{GLS_WEIGHT_DECAY, GLS_WEIGHT_MAX_INC_RATIO, GLS_WEIGHT_MIN_INC_RATIO};
use crate::quantify::pair_matrix::PairMatrix;
use crate::quantify::{quantify_collision_poly_container, quantify_collision_poly_poly};
use crate::util::assertions::tracker_matches_layout;
use jagua_rs::collision_detection::hazards::collector::{BasicHazardCollector, HazardCollector};
use jagua_rs::collision_detection::hazards::HazardEntity;
use jagua_rs::entities::{Layout, PItemKey};
use jagua_rs::geometry::DTransformation;
use log::{debug, warn};
use slotmap::SecondaryMap;

use crate::util::io::{CirclesMap, Circle};

/// Tracker of both collisions between pair of items and collisions with the container.
/// It also stores the weights for every pair of hazards and is used as a cache for collisions.
#[derive(Debug, Clone)]
pub struct CollisionTracker {
    pub size: usize,
    pub pk_idx_map: SecondaryMap<PItemKey, usize>,
    pub pair_collisions: PairMatrix,

    pub circles_map: Option<std::sync::Arc<CirclesMap>>,

    // 缓存：每个 placed item key 对应的全局圆坐标（在当前 layout 下）
    pub cached_global_circles: Option<SecondaryMap<PItemKey, Vec<Circle>>>,

    pub container_collisions: Vec<CTEntry>,
}

pub type CTSnapshot = CollisionTracker;

impl CollisionTracker {
    pub fn new(layout: &Layout, circles_map: Option<std::sync::Arc<CirclesMap>>) -> Self {
        // use the provided layout reference consistently (was `l` in your snippet)
        let size = layout.placed_items.len();

        // Create the tracker, include circles_map field
        let mut ot = Self {
            size,
            pk_idx_map: layout.placed_items.keys().enumerate()
                .map(|(i, pk)| (pk, i))
                .collect(),
            pair_collisions: PairMatrix::new(size),
            container_collisions: vec![CTEntry { weight: 1.0, loss: 0.0 }; size],
            circles_map: circles_map.clone(), // <- store circles map here
            cached_global_circles: None, // will be built below if circles_map present
        };

        // Build cached global circles (if circles_map provided)
        ot.build_cached_global_circles(layout);

        // Recompute the loss for all items
        layout.placed_items.keys().for_each(|pk| {
            ot.recompute_loss_for_item(pk, layout)
        });

        debug_assert!(tracker_matches_layout(&ot, layout));

        ot
    }

    /// 构建 cached_global_circles：把每个 placed item 的局部 circles 变换为当前 layout 下的全局圆
    fn build_cached_global_circles(&mut self, layout: &Layout) {
        if self.circles_map.is_none() {
            self.cached_global_circles = None;
            return;
        }
        let cmap = self.circles_map.as_ref().unwrap();
        let mut map: SecondaryMap<PItemKey, Vec<Circle>> = SecondaryMap::with_capacity(layout.placed_items.len());

        for pk in layout.placed_items.keys() {
            let item_id = layout.placed_items[pk].item_id;
            if let Some(local_circles) = cmap.get(&item_id) {
                // Transform each local circle by the placed transform to world coords
                let dt = layout.placed_items[pk].d_transf;
                let rot = dt.rotation.into_inner();
                let oc = rot.cos();
                let os = rot.sin();
                let otx: f32 = dt.translation.0.into_inner();
                let oty: f32 = dt.translation.1.into_inner();
                let global_circles: Vec<Circle> = local_circles.iter().map(|&(x, y, r)| {
                    let gx = oc * x - os * y + otx;
                    let gy = os * x + oc * y + oty;
                    (gx, gy, r)
                }).collect();
                map.insert(pk, global_circles);
            } else {
                map.insert(pk, Vec::new());
            }
        }

        self.cached_global_circles = Some(map);
    }

    fn recompute_loss_for_item(&mut self, pk: PItemKey, l: &Layout) {
        let idx = self.pk_idx_map[pk];
        let pi = &l.placed_items[pk];
        let shape = &pi.shape;

        // Reset all current loss values for the item
        for i in 0..self.size {
            self.pair_collisions[(idx, i)].loss = 0.0;
        }
        self.container_collisions[idx].loss = 0.0;

        // Compute which hazards are currently colliding with the item
        let mut collector = BasicHazardCollector::with_capacity(l.placed_items.len() + 1);
        l.cde().collect_poly_collisions(shape, &mut collector);
        // Remove the item itself from the detector
        collector.remove_by_entity(&HazardEntity::from((pk, pi)));

        // For each colliding hazard, quantify the collision and store it in the tracker
        for (_, haz) in collector.iter() {
            match haz {
                HazardEntity::PlacedItem { pk: other_pk, .. } => {
                    let shape_other = &l.placed_items[*other_pk].shape;
                    let idx_other = self.pk_idx_map[*other_pk];

                    let loss = quantify_collision_poly_poly(shape, shape_other);
                    if !loss.is_finite() {
                        warn!("[CT] non-finite pair loss for item idx {} vs {}: {}", idx, idx_other, loss);
                        // Skip storing a non-finite loss; treat as zero (safe fallback)
                        self.pair_collisions[(idx, idx_other)].loss = 0.0;
                    } else {
                        // keep only positive losses; if numerical artifact produced <=0 treat as 0
                        if loss > 0.0 {
                            self.pair_collisions[(idx, idx_other)].loss = loss;
                        } else {
                            warn!("[CT] non-positive quantified pair loss (<=0) for item idx {} vs {}: {}", idx, idx_other, loss);
                            self.pair_collisions[(idx, idx_other)].loss = 0.0;
                        }
                    }
                }
                HazardEntity::Exterior => {
                    let loss = quantify_collision_poly_container(shape, l.container.outer_cd.bbox);
                    if !loss.is_finite() {
                        warn!("[CT] non-finite container loss for item idx {}: {}", idx, loss);
                        self.container_collisions[idx].loss = 0.0;
                    } else {
                        if loss > 0.0 {
                            self.container_collisions[idx].loss = loss;
                        } else {
                            warn!("[CT] non-positive quantified container loss (<=0) for item idx {}: {}", idx, loss);
                            self.container_collisions[idx].loss = 0.0;
                        }
                    }
                }
                _ => unimplemented!("unsupported hazard entity"),
            }
        }
    }

    pub fn restore_but_keep_weights(&mut self, cts: &CTSnapshot, layout: &Layout) {
        //Copy the loss and keys, but keep the weights
        self.pk_idx_map = cts.pk_idx_map.clone();
        self.pair_collisions.data.iter_mut()
            .zip(cts.pair_collisions.data.iter())
            .for_each(|(a, b)| a.loss = b.loss);
        self.container_collisions.iter_mut()
            .zip(cts.container_collisions.iter())
            .for_each(|(a, b)| a.loss = b.loss);

        // Restore cached_global_circles if present in snapshot (keep weights but restore cached positions)
        self.cached_global_circles = cts.cached_global_circles.clone();

        debug_assert!(tracker_matches_layout(self, layout));
    }

    pub fn save(&self) -> CTSnapshot {
        self.clone()
    }

    pub fn register_item_move(&mut self, l: &Layout, old_pk: PItemKey, new_pk: PItemKey) {
        //swap the keys in the pk_idx_map
        let idx = self.pk_idx_map.remove(old_pk).unwrap();
        self.pk_idx_map.insert(new_pk, idx);

        // Update cached_global_circles if present: recompute entry for new_pk and remove old_pk
        if let Some(ref mut cache) = self.cached_global_circles {
            // Remove old entry if present
            let _ = cache.remove(old_pk);

            // Recompute for new_pk based on its placed transform in layout
             if let Some(cmap) = &self.circles_map {
                let item_id = l.placed_items[new_pk].item_id;
                if let Some(local) = cmap.get(&item_id) {
                    let dt = l.placed_items[new_pk].d_transf;
                    let rot = dt.rotation.into_inner();
                    let oc = rot.cos();
                    let os = rot.sin();
                    let otx: f32 = dt.translation.0.into_inner();
                    let oty: f32 = dt.translation.1.into_inner();
                    let global_circles: Vec<Circle> = local.iter().map(|&(x, y, r)| {
                        let gx = oc * x - os * y + otx;
                        let gy = os * x + oc * y + oty;
                        (gx, gy, r)
                    }).collect();
                    cache.insert(new_pk, global_circles);
                } else {
                    cache.insert(new_pk, Vec::new());
                }
            } else {
                cache.insert(new_pk, Vec::new());
            }
        }

        self.recompute_loss_for_item(new_pk, l);

        debug_assert!(tracker_matches_layout(self, l));
    }

    /// Algorithm 8 from https://doi.org/10.48550/arXiv.2509.13329
    pub fn update_weights(&mut self) {
        // Find the maximum loss across all entries
        let max_loss = self.pair_collisions.data.iter()
            .chain(self.container_collisions.iter())
            .map(|e| e.loss)
            .fold(0.0_f32, |a, b| a.max(b));

        // Protect against zero max_loss (no collisions) to avoid division by zero
        let has_positive_max = max_loss > 0.0 && max_loss.is_finite();

        // Build reverse mapping idx -> PItemKey so we can print which item corresponds to an index
        let mut idx_to_pk: Vec<Option<jagua_rs::entities::PItemKey>> = vec![None; self.size];
        // iterate over keys to avoid deref issues
        for pk in self.pk_idx_map.keys() {
            let idx = self.pk_idx_map[pk];
            if idx < idx_to_pk.len() {
                idx_to_pk[idx] = Some(pk);
            }
        }

        // constants / clamps
        const WEIGHT_UPPER_CLAMP: f32 = 1.0e30;
        let mut printed_any = false;

        // Update container collision weights
        for i in 0..self.size {
            let e = &mut self.container_collisions[i];
            let multiplier = if !e.loss.is_finite() {
                warn!("[CT] non-finite loss encountered in update_weights (container idx {}): loss={}", i, e.loss);
                GLS_WEIGHT_DECAY
            } else if e.loss == 0.0 || !has_positive_max {
                GLS_WEIGHT_DECAY
            } else {
                let ratio = (e.loss / max_loss).clamp(0.0, 1.0);
                GLS_WEIGHT_MIN_INC_RATIO + (GLS_WEIGHT_MAX_INC_RATIO - GLS_WEIGHT_MIN_INC_RATIO) * ratio
            };

            let mut new_weight = e.weight * multiplier;
            if !new_weight.is_finite() || new_weight <= 0.0 {
                warn!("[CT] computed non-finite or non-positive new_weight for container idx {}: {} -> {}, resetting to 1.0", i, e.weight, new_weight);
                new_weight = 1.0;
            }
            if new_weight > WEIGHT_UPPER_CLAMP {
                if let Some(pk) = idx_to_pk[i] {
                    warn!("[CT] clamping new_weight for container idx {} pk={:?} (weight {} -> {}) clamped_to {}",
                          i, pk, e.weight, new_weight, WEIGHT_UPPER_CLAMP);
                } else {
                    warn!("[CT] clamping new_weight for container idx {} (unknown pk) {} -> {}, clamped_to {}",
                          i, e.weight, new_weight, WEIGHT_UPPER_CLAMP);
                }
                new_weight = WEIGHT_UPPER_CLAMP;
                printed_any = true;
            }
            e.weight = new_weight.max(1.0);
        }

        // Update pair weights (we iterate full matrix, PairMatrix indexing handles symmetry)
        for i in 0..self.size {
            for j in i..self.size {
                let e = &mut self.pair_collisions[(i, j)];
                let multiplier = if !e.loss.is_finite() {
                    warn!("[CT] non-finite loss encountered in update_weights (pair {}-{}): loss={}", i, j, e.loss);
                    GLS_WEIGHT_DECAY
                } else if e.loss == 0.0 || !has_positive_max {
                    GLS_WEIGHT_DECAY
                } else {
                    let ratio = (e.loss / max_loss).clamp(0.0, 1.0);
                    GLS_WEIGHT_MIN_INC_RATIO + (GLS_WEIGHT_MAX_INC_RATIO - GLS_WEIGHT_MIN_INC_RATIO) * ratio
                };

                let mut new_weight = e.weight * multiplier;
                if !new_weight.is_finite() || new_weight <= 0.0 {
                    warn!("[CT] computed non-finite or non-positive new_weight for pair {}-{}: {} -> {}, resetting to 1.0", i, j, e.weight, new_weight);
                    new_weight = 1.0;
                }
                if new_weight > WEIGHT_UPPER_CLAMP {
                    let pk_i = idx_to_pk.get(i).and_then(|o| *o);
                    let pk_j = idx_to_pk.get(j).and_then(|o| *o);
                    warn!("[CT] clamping new_weight for pair {}-{} pk_i={:?} pk_j={:?} weight {} -> {} clamped_to {}",
                          i, j, pk_i, pk_j, e.weight, new_weight, WEIGHT_UPPER_CLAMP);
                    new_weight = WEIGHT_UPPER_CLAMP;
                    printed_any = true;
                }
                e.weight = new_weight.max(1.0);
            }
        }

        if printed_any {
            warn!("[CT] update_weights: one or more weights were clamped (upper clamp {}).", WEIGHT_UPPER_CLAMP);
        }
    }

    pub fn get_pair_weight(&self, pk1: PItemKey, pk2: PItemKey) -> f32 {
        let (idx1, idx2) = (self.pk_idx_map[pk1], self.pk_idx_map[pk2]);
        self.pair_collisions[(idx1, idx2)].weight
    }

    pub fn get_container_weight(&self, pk: PItemKey) -> f32 {
        let idx = self.pk_idx_map[pk];
        self.container_collisions[idx].weight
    }

    /// Algorithm 1 from https://doi.org/10.48550/arXiv.2509.13329
    /// Evaluations between item pairs are stored in this data-structure for quick and easy retrieval.
    pub fn get_pair_loss(&self, pk1: PItemKey, pk2: PItemKey) -> f32 {
        let (idx1, idx2) = (self.pk_idx_map[pk1], self.pk_idx_map[pk2]);
        self.pair_collisions[(idx1, idx2)].loss
    }

    pub fn get_container_loss(&self, pk: PItemKey) -> f32 {
        let idx = self.pk_idx_map[pk];
        self.container_collisions[idx].loss
    }

    pub fn get_loss(&self, pk: PItemKey) -> f32 {
        let idx = self.pk_idx_map[pk];

        let pair_loss = (0..self.size)
            .map(|i| self.pair_collisions[(idx, i)].loss)
            .sum::<f32>();

        self.container_collisions[idx].loss + pair_loss
    }

    pub fn get_weighted_loss(&self, pk: PItemKey) -> f32 {
        let idx = self.pk_idx_map[pk];

        let w_pair_loss = (0..self.size)
            .map(|i| self.pair_collisions[(idx, i)].weighted_loss())
            .sum::<f32>();

        self.container_collisions[idx].weighted_loss() + w_pair_loss
    }

    pub fn get_total_loss(&self) -> f32 {
        let cont_o = self.container_collisions.iter().map(|e| e.loss).sum::<f32>();

        let pair_o = self.pair_collisions.data.iter()
            .map(|e| e.loss)
            .sum::<f32>();

        cont_o + pair_o
    }

    pub fn get_total_weighted_loss(&self) -> f32 {
        let cont_w_o = self.container_collisions.iter()
            .map(|e| e.weighted_loss())
            .sum::<f32>();

        let pair_w_o = self.pair_collisions.data.iter()
            .map(|e| e.weighted_loss())
            .sum::<f32>();

        cont_w_o + pair_w_o
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CTEntry {
    pub loss: f32,
    pub weight: f32,
}

impl CTEntry {
    pub fn weighted_loss(&self) -> f32 {
        self.weight * self.loss
    }
}