use std::sync::atomic::{AtomicUsize, Ordering};

pub static FAST_PATH_HITS: AtomicUsize = AtomicUsize::new(0);

use crate::quantify::quantify_collision_poly_container;
#[cfg(not(feature = "simd"))]
use crate::quantify::quantify_collision_poly_poly;
#[cfg(feature = "simd")]
use crate::quantify::simd::circles_soa::CirclesSoA;
#[cfg(feature = "simd")]
use crate::quantify::simd::quantify_collision_poly_poly_simd;
use crate::quantify::tracker::CollisionTracker;
use crate::util::assertions;
use crate::util::bit_reversal_iterator::BitReversalIterator;
use float_cmp::approx_eq;
use jagua_rs::collision_detection::hazards::collector::HazardCollector;
use jagua_rs::collision_detection::hazards::{HazKey, HazardEntity};
use jagua_rs::collision_detection::quadtree::QTHazPresence;
use jagua_rs::collision_detection::CDEngine;
use jagua_rs::entities::Layout;
use jagua_rs::entities::PItemKey;
use jagua_rs::geometry::geo_traits::TransformableFrom;
use jagua_rs::geometry::primitives::SPolygon;
use jagua_rs::geometry::DTransformation;
use slotmap::SecondaryMap;
use std::f32::consts::PI;

/// Functionally identical to [`CDEngine::collect_poly_collisions`], but with early return.
/// Collision collection will stop as soon as the loss exceeds the `loss_bound` of the detector.
pub fn collect_poly_collisions_in_detector_custom(
    cde: &CDEngine,
    dt: &DTransformation,
    shape_buffer: &mut SPolygon,
    reference_shape: &SPolygon,
    collector: &mut SpecializedHazardCollector,
) {
    let t = dt.compose();
    // transform the shape buffer to the new position
    let shape = shape_buffer.transform_from(reference_shape, &t);

    // --- Dump to file: if SPARROW_DUMP_SHAPE env var is set, write a dump file with polygon vertices and circles
    // if std::env::var("SPARROW_DUMP_SHAPE").is_ok() {
    //     // Optional: restrict to a single item id if SPARROW_DUMP_ITEM_ID is set
    //     let do_dump = if let Ok(filter_id) = std::env::var("SPARROW_DUMP_ITEM_ID") {
    //         let moving_pk: PItemKey = collector.current_pk;
    //         let moving_item_id = collector.layout.placed_items[moving_pk].item_id;
    //         filter_id == moving_item_id.to_string()
    //     } else {
    //         true
    //     };

        //if do_dump {
        {
            use std::time::{SystemTime, UNIX_EPOCH};
            let moving_pk: PItemKey = collector.current_pk;
            let moving_item_id = collector.layout.placed_items[moving_pk].item_id;
            let ts = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();
            let out_dir = "output/dumps";
            if let Err(e) = std::fs::create_dir_all(out_dir) {
                log::error!("[DUMP] failed to create dump dir {}: {}", out_dir, e);
            } else {
                let filename = format!("{}/dump_shape_{}_{}.txt", out_dir, moving_item_id, ts);
                let mut content = String::new();
                content += &format!("timestamp: {}\n", ts);
                content += &format!("current_pk: {:?}\n", moving_pk);
                content += &format!("moving_item_id: {}\n\n", moving_item_id);

                // vertices
                content += &format!("vertices_count: {}\n", shape.vertices.len());
                for v in shape.vertices.iter() {
                    content += &format!("({:.6}, {:.6})\n", v.x(), v.y());
                }
                content += "\n";

                // surrogate poles (world coords)
                let poles = shape.surrogate().poles.iter().collect::<Vec<_>>();
                content += &format!("surrogate_poles_count: {}\n", poles.len());
                for p in poles.iter() {
                    content += &format!("{:.6}, {:.6}, {:.6}\n", p.center.x(), p.center.y(), p.radius);
                }
                content += "\n";

                // IMPORTANT: use local circles + candidate dt (same source as polygon candidate)
                if let Some(cmap) = collector.ct.circles_map.as_ref() {
                    if let Some(local_circles) = cmap.get(&moving_item_id) {
                        let rot_new: f32 = dt.rotation.into_inner();
                        let c_new = rot_new.cos();
                        let s_new = rot_new.sin();
                        let tx_new: f32 = dt.translation.0.into_inner();
                        let ty_new: f32 = dt.translation.1.into_inner();

                        let mut mapped_global: Vec<(f32, f32, f32)> = Vec::with_capacity(local_circles.len());
                        for &(lx, ly, r) in local_circles.iter() {
                            let gx = c_new * lx - s_new * ly + tx_new;
                            let gy = s_new * lx + c_new * ly + ty_new;
                            mapped_global.push((gx, gy, r));
                        }

                        content += &format!("input_circles_world_count: {}\n", mapped_global.len());
                        for (cx, cy, r) in mapped_global.iter() {
                            content += &format!("(x-{:.6})^2+(y-{:.6})^2={:.6}^2\n", cx, cy, r);
                        }
                    } else {
                        content += "input_circles_world_count: 0 (moving item has no circles entry)\n";
                    }
                } else {
                    content += "input_circles_world: none (no circles_map present)\n";
                }

                match std::fs::write(&filename, content) {
                    Ok(_) => log::info!("[DUMP] wrote dump to {}", filename),
                    Err(e) => log::error!("[DUMP] failed to write dump to {}: {}", filename, e),
                }
            }
        }
    //}

    #[cfg(feature = "simd")]
    collector.poles_soa.load(&shape.surrogate().poles);

    {
        // early poles checks
        let area_threshold = shape.area * 0.5 / PI;
        let mut area_sum = 0.0;
        for pole in shape.surrogate().poles.iter() {
            cde.quadtree.collect_collisions(pole, collector);
            if collector.early_terminate(shape) {
                return;
            }
            area_sum += pole.radius * pole.radius;
            if area_sum > area_threshold {
                break;
            }
        }
    }

    // Find the virtual root of the quadtree for the shape's bounding box.
    let v_quadtree = cde.get_virtual_root(shape.bbox);

    // ============================
    // Circles fast-path
    // moving circles: local + candidate dt (direct)
    // other circles: cached world circles
    // ============================
    if let Some(cache) = &collector.ct.cached_global_circles {
        let moving_pk = collector.current_pk;
        let moving_item_id = collector.layout.placed_items[moving_pk].item_id;

        // Build moving candidate world circles directly from local circles
        if let Some(cmap) = &collector.ct.circles_map {
            if let Some(local_circles) = cmap.get(&moving_item_id) {
                let rot_new: f32 = dt.rotation.into_inner();
                let c_new = rot_new.cos();
                let s_new = rot_new.sin();
                let tx_new: f32 = dt.translation.0.into_inner();
                let ty_new: f32 = dt.translation.1.into_inner();

                let mut my_global = Vec::with_capacity(local_circles.len());
                let mut my_max_r = 0.0_f32;
                for &(lx, ly, r) in local_circles.iter() {
                    let gx = c_new * lx - s_new * ly + tx_new;
                    let gy = s_new * lx + c_new * ly + ty_new;
                    my_global.push((gx, gy, r));
                    if r > my_max_r {
                        my_max_r = r;
                    }
                }

                // iterate other hazards
                for qt_haz in v_quadtree.hazards.iter() {
                    if matches!(qt_haz.presence, QTHazPresence::None) {
                        continue;
                    }
                    if collector.contains_key(qt_haz.hkey) {
                        continue;
                    }

                    match &qt_haz.entity {
                        HazardEntity::PlacedItem { pk: other_pk, .. } => {
                            let other_pk = *other_pk;

                            // read other's world circles from cache
                            if let Some(other_world_circles) = cache.get(other_pk) {
                                // bbox coarse reject
                                let other_bbox = collector.layout.placed_items[other_pk].shape.bbox;
                                if other_bbox.x_min > shape.bbox.x_max + my_max_r {
                                    continue;
                                }
                                if other_bbox.x_max < shape.bbox.x_min - my_max_r {
                                    continue;
                                }
                                if other_bbox.y_min > shape.bbox.y_max + my_max_r {
                                    continue;
                                }
                                if other_bbox.y_max < shape.bbox.y_min - my_max_r {
                                    continue;
                                }

                                let mut hit = false;
                                'other_loop: for &(ogx, ogy, orr) in other_world_circles.iter() {
                                    for &(mx, my, mr) in &my_global {
                                        let dx = mx - ogx;
                                        let dy = my - ogy;
                                        let rsum = mr + orr - 1e-6_f32;
                                        if dx * dx + dy * dy < rsum * rsum {
                                            hit = true;
                                            break 'other_loop;
                                        }
                                    }
                                }

                                if hit {
                                    collector.insert(qt_haz.hkey, qt_haz.entity);
                                    FAST_PATH_HITS.fetch_add(1, Ordering::Relaxed);
                                    log::debug!(
                                        "[S-FAST] hit moving_pk={:?} other_pk={:?} hkey={:?}",
                                        moving_pk,
                                        other_pk,
                                        qt_haz.hkey
                                    );
                                    if collector.early_terminate(&shape) {
                                        return;
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    // Collect collisions for each edge of the polygon.
    let custom_edge_iter = BitReversalIterator::new(shape.n_vertices()).map(|i| shape.edge(i));
    for edge in custom_edge_iter {
        v_quadtree.collect_collisions(&edge, collector);
        if collector.early_terminate(shape) {
            return;
        }
    }

    // containment checks
    for qt_haz in v_quadtree.hazards.iter() {
        match &qt_haz.presence {
            QTHazPresence::None | QTHazPresence::Entire => {}
            QTHazPresence::Partial(_) => {
                if !collector.contains_key(qt_haz.hkey) {
                    let h_shape = &cde.hazards_map[qt_haz.hkey].shape;
                    if cde.detect_containment_collision(shape, h_shape, qt_haz.entity) {
                        collector.insert(qt_haz.hkey, qt_haz.entity);
                        if collector.early_terminate(shape) {
                            return;
                        }
                    }
                }
            }
        }
    }

    debug_assert!(
        assertions::custom_pipeline_matches_jaguars(shape, collector),
        "Custom pipeline deviates from native jagua-rs pipeline"
    );
}

/// Specialized version of [`HazardCollector`]
/// This struct computes the loss incrementally on the fly and caches the result.
/// Allows for early termination if the loss exceeds a certain upperbound.
pub struct SpecializedHazardCollector<'a> {
    pub layout: &'a Layout,
    pub ct: &'a CollisionTracker,
    pub current_pk: PItemKey,
    pub current_haz_key: HazKey,
    pub detected: SecondaryMap<HazKey, (HazardEntity, usize)>,
    pub idx_counter: usize,
    pub loss_cache: (usize, f32),
    pub loss_bound: f32,
    #[cfg(feature = "simd")]
    pub poles_soa: CirclesSoA,
}

impl<'a> SpecializedHazardCollector<'a> {
    pub fn new(layout: &'a Layout, ct: &'a CollisionTracker, current_pk: PItemKey) -> Self {
        let current_haz_key = layout
            .cde()
            .haz_key_from_pi_key(current_pk)
            .expect("placed item should be registered in the CDE");
        Self {
            layout,
            ct,
            current_pk,
            current_haz_key,
            detected: SecondaryMap::with_capacity(layout.placed_items.len() + 1),
            idx_counter: 0,
            loss_cache: (0, 0.0),
            loss_bound: f32::INFINITY,
            #[cfg(feature = "simd")]
            poles_soa: CirclesSoA::new(),
        }
    }

    pub fn reload(&mut self, loss_bound: f32) {
        self.detected.clear();
        self.idx_counter = 0;
        self.loss_cache = (0, 0.0);
        self.loss_bound = loss_bound;
    }

    pub fn iter_with_index(&self) -> impl Iterator<Item = &(HazardEntity, usize)> {
        self.detected.values()
    }

    pub fn early_terminate(&mut self, shape: &SPolygon) -> bool {
        self.loss(shape) > self.loss_bound
    }

    pub fn loss(&mut self, shape: &SPolygon) -> f32 {
        let (cache_idx, cached_loss) = self.loss_cache;
        if cache_idx < self.idx_counter {
            // additional hazards were detected, update the cache
            let extra_loss: f32 = self
                .iter_with_index()
                .filter(|(_, idx)| *idx >= cache_idx)
                .map(|(h, _)| self.calc_weighted_loss(h, shape))
                .sum();
            self.loss_cache = (self.idx_counter, cached_loss + extra_loss);
        }
        debug_assert!(approx_eq!(
            f32,
            self.loss_cache.1,
            self.iter()
                .map(|(_, he)| self.calc_weighted_loss(he, shape))
                .sum()
        ));
        self.loss_cache.1
    }

    fn calc_weighted_loss(&self, haz: &HazardEntity, shape: &SPolygon) -> f32 {
        match haz {
            HazardEntity::PlacedItem { pk: other_pk, .. } => {
                let other_shape = &self.layout.placed_items[*other_pk].shape;

                #[cfg(not(feature = "simd"))]
                let loss = quantify_collision_poly_poly(other_shape, shape);
                #[cfg(feature = "simd")]
                let loss = quantify_collision_poly_poly_simd(other_shape, shape, &self.poles_soa);

                let weight = self.ct.get_pair_weight(self.current_pk, *other_pk);
                loss * weight
            }
            HazardEntity::Exterior => {
                let loss =
                    quantify_collision_poly_container(shape, self.layout.container.outer_cd.bbox);
                let weight = self.ct.get_container_weight(self.current_pk);
                loss * weight
            }
            _ => unimplemented!("unsupported hazard entity"),
        }
    }
}

impl<'a> HazardCollector for SpecializedHazardCollector<'a> {
    fn contains_key(&self, hkey: HazKey) -> bool {
        self.detected.contains_key(hkey) || hkey == self.current_haz_key
    }

    fn insert(&mut self, hkey: HazKey, entity: HazardEntity) {
        debug_assert!(!self.contains_key(hkey));
        self.detected.insert(hkey, (entity, self.idx_counter));
        self.idx_counter += 1;
    }

    fn remove_by_key(&mut self, hkey: HazKey) {
        let (_, idx) = self
            .detected
            .remove(hkey)
            .expect("key should be present in the collector");
        if idx < self.loss_cache.0 {
            //wipe the cache if a hazard was removed that was in it
            self.loss_cache = (0, 0.0);
        }
    }

    fn is_empty(&self) -> bool {
        self.detected.is_empty()
    }

    fn len(&self) -> usize {
        self.detected.len()
    }

    fn iter(&self) -> impl Iterator<Item = (HazKey, &HazardEntity)> {
        self.detected.iter().map(|(k, (h, _))| (k, h))
    }
}