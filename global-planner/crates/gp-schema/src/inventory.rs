// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fixed heterogeneous GPU fleet inventory and conservation checks.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::SchemaValidationError;
use crate::pool_spec::PoolSpec;

/// Hardware GPU SKU identifier (e.g., `"GB300"`, `"B200"`, `"H200"`, or any
/// arbitrary accelerator SKU string).
#[derive(
    Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[schemars(with = "String")]
#[serde(try_from = "String", into = "String")]
pub struct GpuSku(String);

impl GpuSku {
    pub fn new(value: impl Into<String>) -> Result<Self, SchemaValidationError> {
        let value = value.into();
        if value.is_empty()
            || value.trim() != value
            || value.chars().any(char::is_control)
            || value.len() > 64
        {
            return Err(SchemaValidationError::InvalidField {
                field: "sku",
                reason: "must be 1-64 bytes without surrounding whitespace or control characters",
            });
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for GpuSku {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for GpuSku {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl TryFrom<String> for GpuSku {
    type Error = SchemaValidationError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<GpuSku> for String {
    fn from(sku: GpuSku) -> Self {
        sku.0
    }
}

/// Fixed GPU count for one hardware SKU (optionally scoped to a region).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SkuCapacity {
    /// GPU SKU identifier (e.g., `"GB300"`, `"B200"`, `"H200"`).
    pub sku: GpuSku,
    /// Fixed total number of GPUs of this SKU available in the fleet.
    pub count: u32,
    /// Optional region where these GPUs reside. Omit for region-agnostic fleets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    /// Optional GPUs per node for topology-aware planning (e.g., 8 or 72).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpus_per_node: Option<u32>,
}

/// Summary of GPU consumption against a fixed [`FleetInventory`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InventoryUsage {
    pub total_available_gpus: u64,
    pub total_allocated_gpus: u64,
    pub available_by_sku: BTreeMap<GpuSku, u64>,
    pub allocated_by_sku: BTreeMap<GpuSku, u64>,
    pub unallocated_by_sku: BTreeMap<GpuSku, u64>,
}

/// Fixed heterogeneous GPU inventory available to the Global Planner.
///
/// The planner allocates existing GPUs from this inventory across pools and
/// never adds or removes total GPUs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct FleetInventory {
    /// Fixed GPU counts by SKU (and optional region).
    pub skus: Vec<SkuCapacity>,
}

impl FleetInventory {
    /// Validates internal invariants of the inventory.
    pub fn validate(&self) -> Result<(), SchemaValidationError> {
        let mut seen: BTreeSet<(&GpuSku, Option<&str>)> = BTreeSet::new();
        let mut total_gpus = 0u64;

        for entry in &self.skus {
            if let Some(region) = &entry.region
                && (region.is_empty()
                    || region.trim() != region
                    || region.chars().any(char::is_control))
            {
                return Err(SchemaValidationError::InvalidField {
                    field: "region",
                    reason: "must be non-empty without surrounding whitespace or control characters",
                });
            }
            if let Some(per_node) = entry.gpus_per_node
                && per_node == 0
            {
                return Err(SchemaValidationError::InvalidField {
                    field: "gpus_per_node",
                    reason: "must be >= 1 when specified",
                });
            }
            if !seen.insert((&entry.sku, entry.region.as_deref())) {
                return Err(SchemaValidationError::DuplicateInventoryEntry {
                    sku: entry.sku.clone(),
                    region: entry.region.clone(),
                });
            }
            total_gpus = total_gpus.checked_add(u64::from(entry.count)).ok_or(
                SchemaValidationError::InvalidField {
                    field: "skus",
                    reason: "total GPU count overflowed u64",
                },
            )?;
        }

        if total_gpus == 0 {
            return Err(SchemaValidationError::EmptyInventory);
        }
        Ok(())
    }

    /// Total fixed GPUs across all SKUs and regions.
    pub fn total_gpus(&self) -> u64 {
        self.skus.iter().map(|entry| u64::from(entry.count)).sum()
    }

    /// Aggregate fixed GPU counts keyed by [`GpuSku`].
    pub fn total_by_sku(&self) -> BTreeMap<GpuSku, u64> {
        let mut totals = BTreeMap::new();
        for entry in &self.skus {
            *totals.entry(entry.sku.clone()).or_insert(0) += u64::from(entry.count);
        }
        totals
    }

    /// Validates fixed GPU inventory conservation for `pools` and returns the
    /// resulting [`InventoryUsage`] summary.
    ///
    /// Enforces:
    /// - Every SKU referenced by any pool exists in this inventory.
    /// - Regional pools respect per-`(sku, region)` budgets when regional
    ///   inventory entries exist for that SKU.
    /// - Total allocated GPUs per SKU never exceed the fixed inventory count.
    pub fn validate_allocations(
        &self,
        pools: &[PoolSpec],
    ) -> Result<InventoryUsage, SchemaValidationError> {
        self.validate()?;

        let available_by_sku = self.total_by_sku();
        let mut available_by_sku_region: BTreeMap<(&GpuSku, Option<&str>), u64> = BTreeMap::new();
        let mut skus_with_regional_entries: BTreeSet<&GpuSku> = BTreeSet::new();
        let mut skus_with_global_entries: BTreeSet<&GpuSku> = BTreeSet::new();

        for entry in &self.skus {
            *available_by_sku_region
                .entry((&entry.sku, entry.region.as_deref()))
                .or_insert(0) += u64::from(entry.count);
            if entry.region.is_some() {
                skus_with_regional_entries.insert(&entry.sku);
            } else {
                skus_with_global_entries.insert(&entry.sku);
            }
        }

        let mut allocated_by_sku: BTreeMap<GpuSku, u64> = BTreeMap::new();
        let mut allocated_by_sku_region: BTreeMap<(GpuSku, String), u64> = BTreeMap::new();

        for pool in pools {
            let pool_allocs = pool.gpu_allocations()?;
            for (sku, requested) in pool_allocs {
                if !available_by_sku.contains_key(&sku) {
                    return Err(SchemaValidationError::UnknownGpuSku {
                        virtual_pool_id: pool.virtual_pool_id.clone(),
                        sku,
                        region: pool.region.clone(),
                    });
                }

                // If inventory defines regional buckets for this SKU, enforce
                // regional conservation for pools placed in a region (or reject
                // pools with no region if there is no global fallback bucket).
                if skus_with_regional_entries.contains(&sku) {
                    match pool.region.as_deref() {
                        Some(region) => {
                            let regional_avail = available_by_sku_region
                                .get(&(&sku, Some(region)))
                                .copied()
                                .unwrap_or(0);
                            if regional_avail == 0 && !skus_with_global_entries.contains(&sku) {
                                return Err(SchemaValidationError::UnknownGpuSku {
                                    virtual_pool_id: pool.virtual_pool_id.clone(),
                                    sku,
                                    region: Some(region.to_owned()),
                                });
                            }
                            if regional_avail > 0 {
                                let entry = allocated_by_sku_region
                                    .entry((sku.clone(), region.to_owned()))
                                    .or_insert(0);
                                *entry = entry.checked_add(requested).ok_or_else(|| {
                                    SchemaValidationError::GpuCountOverflow {
                                        virtual_pool_id: pool.virtual_pool_id.clone(),
                                    }
                                })?;
                                let global_spare = available_by_sku_region
                                    .get(&(&sku, None))
                                    .copied()
                                    .unwrap_or(0);
                                if *entry > regional_avail.saturating_add(global_spare) {
                                    return Err(SchemaValidationError::GpuOverAllocated {
                                        sku,
                                        region: Some(region.to_owned()),
                                        requested: *entry,
                                        available: regional_avail.saturating_add(global_spare),
                                    });
                                }
                            }
                        }
                        None if !skus_with_global_entries.contains(&sku) => {
                            return Err(SchemaValidationError::InvalidPoolConfig {
                                virtual_pool_id: pool.virtual_pool_id.clone(),
                                field: "region",
                                reason: "must specify a region when fleet inventory for this SKU is partitioned by region",
                            });
                        }
                        None => {}
                    }
                }

                let total_entry = allocated_by_sku.entry(sku.clone()).or_insert(0);
                *total_entry = total_entry.checked_add(requested).ok_or_else(|| {
                    SchemaValidationError::GpuCountOverflow {
                        virtual_pool_id: pool.virtual_pool_id.clone(),
                    }
                })?;

                let max_for_sku = available_by_sku[&sku];
                if *total_entry > max_for_sku {
                    return Err(SchemaValidationError::GpuOverAllocated {
                        sku,
                        region: None,
                        requested: *total_entry,
                        available: max_for_sku,
                    });
                }
            }
        }

        let mut unallocated_by_sku = BTreeMap::new();
        for (sku, available) in &available_by_sku {
            let allocated = allocated_by_sku.get(sku).copied().unwrap_or(0);
            unallocated_by_sku.insert(sku.clone(), available.saturating_sub(allocated));
        }

        let total_available_gpus = self.total_gpus();
        let total_allocated_gpus = allocated_by_sku.values().copied().sum();

        Ok(InventoryUsage {
            total_available_gpus,
            total_allocated_gpus,
            available_by_sku,
            allocated_by_sku,
            unallocated_by_sku,
        })
    }
}
