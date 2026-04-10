use std::collections::HashMap;
pub type Circle = (f32, f32, f32);       // (x, y, r)
pub type CirclesMap = HashMap<usize, Vec<Circle>>; // item id -> circles
use serde_json::Value;

use crate::EPOCH;
use anyhow::{Context, Result};
use clap::Parser;
use jagua_rs::probs::spp::io::ext_repr::{ExtSPInstance, ExtSPSolution};
use log::{log, Level, LevelFilter};
use serde::{Deserialize, Serialize};
use std::fs;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use svg::Document;

#[derive(Parser)]
pub struct MainCli {
    /// Path to input file (mandatory)
    #[arg(short = 'i', long, help = "Path to the input JSON file, or a solution JSON file for warm starting")]
    pub input: String,

    /// Global time limit in seconds (mutually exclusive with -e and -c)
    #[arg(short = 't', long, conflicts_with_all = &["exploration", "compression"], help = "Set a global time limit (in seconds)")]
    pub global_time: Option<u64>,

    /// Exploration time limit in seconds (requires compression time)
    #[arg(short = 'e', long, requires = "compression", help = "Set the exploration phase time limit (in seconds)")]
    pub exploration: Option<u64>,

    /// Compression time limit in seconds (requires exploration time)
    #[arg(short = 'c', long, requires = "exploration", help = "Set the compression phase time limit (in seconds)")]
    pub compression: Option<u64>,

    /// Enable early and automatic termination
    #[arg(short = 'x', long, help = "Enable early termination of the optimization process")]
    pub early_termination: bool,

    #[arg(short = 's', long, help = "Fixed seed for the random number generator")]
    pub rng_seed: Option<u64>,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct ExtSPOutput {
    #[serde(flatten)]
    pub instance: ExtSPInstance,
    pub solution: ExtSPSolution,
}

pub fn init_logger(level_filter: LevelFilter, log_file_path: &Path) -> Result<()> {
    //remove old log file
    let _ = fs::remove_file(log_file_path);
    fern::Dispatch::new()
        // Perform allocation-free log formatting
        .format(|out, message, record| {
            let handle = std::thread::current();
            let thread_name = handle.name().unwrap_or("-");

            let duration = EPOCH.elapsed();
            let sec = duration.as_secs() % 60;
            let min = (duration.as_secs() / 60) % 60;
            let hours = (duration.as_secs() / 60) / 60;

            let prefix = format!(
                "[{}] [{:0>2}:{:0>2}:{:0>2}] <{}>",
                record.level(),
                hours,
                min,
                sec,
                thread_name,
            );

            out.finish(format_args!("{:<25}{}", prefix, message))
        })
        // Add blanket level filter -
        .level(level_filter)
        .chain(std::io::stdout())
        .chain(fern::log_file(log_file_path)?)
        .apply()?;
    log!(
        Level::Info,
        "[EPOCH]: {}",
        jiff::Timestamp::now()
    );
    Ok(())
}


pub fn write_svg(document: &Document, path: &Path, log_lvl: Level) -> Result<()> {
    //make sure the parent directory exists
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).context("could not create parent directory for svg file")?;
    }
    svg::save(path, document)?;
    log!(log_lvl,
        "[IO] svg exported to file://{}",
        fs::canonicalize(path)
            .expect("could not canonicalize path")
            .to_str()
            .unwrap()
    );
    Ok(())
}

pub fn write_json(json: &impl Serialize, path: &Path, log_lvl: Level) -> Result<()> {
    let file = File::create(path)?;
    serde_json::to_writer_pretty(file, json)?;
    log!(log_lvl,
        "[IO] json exported to file://{}",
        fs::canonicalize(path)
            .expect("could not canonicalize path")
            .to_str()
            .unwrap()
    );
    Ok(())
}

pub fn read_spp_input(path: &Path) -> Result<(ExtSPInstance, Option<ExtSPSolution>)> {
    let input_str = fs::read_to_string(path).context("could not read input file")?;
    //try parsing a full output (instance + solution)
    match serde_json::from_str::<ExtSPOutput>(&input_str) {
        Ok(ext_output) => {
            Ok((ext_output.instance, Some(ext_output.solution)))
        }
        Err(_) => {
            //try parsing just the instance
            let ext_instance = serde_json::from_str::<ExtSPInstance>(&input_str)
                .context("could not parse instance from input file")?;
            Ok((ext_instance, None))
        }
    }
}

pub fn read_spp_input_with_circles(path: &Path) -> Result<(ExtSPInstance, Option<ExtSPSolution>, CirclesMap)> {
    let input_str = fs::read_to_string(path).context("could not read input file")?;
    let v: Value = serde_json::from_str(&input_str).context("invalid json")?;

    // Try detect full output (instance + solution) first: similar to previous logic
    // We'll normalize to an object that contains an instance object (the same shape as ExtSPInstance)
    // The instance object is either the top-level object (when file is instance), or ext_output.instance
    let (instance_value, solution_value_opt) = if let Some(obj) = v.as_object() {
        if obj.get("solution").is_some() || obj.get("instance").is_some() {
            // Could be ExtSPOutput or similar: try to extract "instance"
            if let Some(inst_v) = obj.get("instance") {
                (inst_v.clone(), obj.get("solution").cloned())
            } else {
                // maybe this is an ExtSPOutput but named differently, fallback to v itself
                (v.clone(), obj.get("solution").cloned())
            }
        } else {
            // no solution, v itself is the instance
            (v.clone(), None)
        }
    } else {
        (v.clone(), None)
    };

    // We'll walk instance_value["items"] and extract optional "circles" arrays
    let mut circles_map: CirclesMap = HashMap::new();

    let mut instance_value_mut = instance_value.clone(); // we'll mutate a copy to remove circles field
    if let Some(items) = instance_value_mut.get_mut("items") {
        if let Some(items_arr) = items.as_array_mut() {
            for (idx, item_v) in items_arr.iter_mut().enumerate() {
                // Determine item id: prefer explicit "id" field, otherwise use index
                let item_id = item_v.get("id").and_then(|idv| idv.as_u64()).map(|x| x as usize).unwrap_or(idx);

                if let Some(circles_v) = item_v.get_mut("circles") {
                    // Expect circles_v to be array of [ [x,y,r], [x,y,r], ... ] or objects
                    let mut circles_for_item: Vec<Circle> = Vec::new();
                    if let Some(c_arr) = circles_v.as_array() {
                        for c in c_arr {
                            // support both array [x,y,r] and object {"x":..,"y":..,"r":..}
                            if let Some(c_point) = c.as_array() && c_point.len() >= 3 {
                                let x = c_point[0].as_f64().unwrap_or(0.0) as f32;
                                let y = c_point[1].as_f64().unwrap_or(0.0) as f32;
                                let r = c_point[2].as_f64().unwrap_or(0.0) as f32;
                                if r > 0.0 {
                                    circles_for_item.push((x, y, r));
                                }
                            } else if let Some(c_obj) = c.as_object() {
                                let x = c_obj.get("x").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                                let y = c_obj.get("y").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                                let r = c_obj.get("r").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                                if r > 0.0 {
                                    circles_for_item.push((x, y, r));
                                }
                            }
                        }
                    }

                    if !circles_for_item.is_empty() {
                        circles_map.insert(item_id, circles_for_item);
                    }

                    // Remove circles field so deserialization into ExtSPInstance won't fail
                    if let Some(obj) = item_v.as_object_mut() {
                        obj.remove("circles");
                    }
                }
            }
        }
    }

    // Now deserialize instance_value_mut into ExtSPInstance
    let instance_json = serde_json::to_string(&instance_value_mut).context("failed to reserialize instance value")?;
    let ext_instance: ExtSPInstance = serde_json::from_str(&instance_json).context("could not parse instance from input file")?;

    // parse solution if present (reuse previous logic)
    let ext_solution = if let Some(sol_v) = solution_value_opt {
        match serde_json::from_value::<ExtSPSolution>(sol_v) {
            Ok(s) => Some(s),
            Err(_) => None,
        }
    } else { None };

    Ok((ext_instance, ext_solution, circles_map))
}