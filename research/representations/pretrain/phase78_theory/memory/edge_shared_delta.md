# SEH1 neutral shared pool compiler delta
The prior 235-check neutral relation control compared separate A/B matrix row pools (SEF1) and legacy/direct. Training SEH1 already had a verified fixed shared row map, but that actual full wire was omitted from neutral alternatives. Ordinary compile now emits SharedEdgeModel for each verified exact factor using one pool across all A/B rows, alongside SEF1. Each numeric factor verified once; alternate physical wire preparation charged. The model object wire is actual SEH1, reader restores exact tied grouping, delegate to identical EdgeModel. This preserves frozen law, not necessarily untied future edit family (row identity is a learned structural parameter). Old replay control explicitly include_shared=False to reproduce its earlier comparison; no old raw replay now. 
Code-price-only control on same constructed six-rule relation: ordinary compile (no optional LP) chooses row_ray_observed_shared,134B and3 lanes vs SEG1 direct141B7 lanes and SYG1 legacy180B. Only offered Pareto. Full exact coefficient equality and canonical reader verified; no new raw query or natural data. Actual prep .0197s, all offered wires1553B; no runtime throughput claim. 
{
  "selected": "row_ray_observed_shared",
  "bytes": 134,
  "sha256": "73d83afcc35f7afbd8b415b387bb9679a83081d92338d8016a9c4a8a71e9b6e5",
  "latent_lanes": 3,
  "groups": 3,
  "full_legacy_bytes": 180,
  "compiler": {
    "selected": "row_ray_observed_shared",
    "offers": [
      {
        "name": "numeric_direct",
        "wire_bytes": 141,
        "message_lanes": 7,
        "factor_entries": 44,
        "rule_mul_upper": [
          0,
          0,
          0,
          1,
          3,
          7
        ],
        "rule_add_upper": [
          0,
          0,
          0,
          3,
          9,
          21
        ],
        "query_mul_upper": null,
        "query_add_upper": null,
        "admitted": true
      },
      {
        "name": "legacy_SYG1",
        "wire_bytes": 180,
        "message_lanes": 7,
        "factor_entries": 22,
        "rule_mul_upper": [
          0,
          0,
          0,
          1,
          3,
          7
        ],
        "rule_add_upper": [
          0,
          0,
          0,
          3,
          9,
          21
        ],
        "query_mul_upper": null,
        "query_add_upper": null,
        "admitted": true
      },
      {
        "name": "column_ray_observed",
        "wire_bytes": 168,
        "message_lanes": 4,
        "factor_entries": 28,
        "rule_mul_upper": [
          0,
          0,
          0,
          1,
          3,
          7
        ],
        "rule_add_upper": [
          0,
          0,
          0,
          1,
          3,
          7
        ],
        "query_mul_upper": null,
        "query_add_upper": null,
        "admitted": true
      },
      {
        "name": "column_ray_observed_shared",
        "wire_bytes": 151,
        "message_lanes": 4,
        "factor_entries": 28,
        "rule_mul_upper": [
          0,
          0,
          0,
          1,
          3,
          7
        ],
        "rule_add_upper": [
          0,
          0,
          0,
          1,
          3,
          7
        ],
        "query_mul_upper": null,
        "query_add_upper": null,
        "admitted": true
      },
      {
        "name": "row_ray_observed",
        "wire_bytes": 163,
        "message_lanes": 3,
        "factor_entries": 19,
        "rule_mul_upper": [
          0,
          0,
          0,
          1,
          3,
          7
        ],
        "rule_add_upper": [
          0,
          0,
          0,
          0,
          0,
          0
        ],
        "query_mul_upper": null,
        "query_add_upper": null,
        "admitted": true
      },
      {
        "name": "row_ray_observed_shared",
        "wire_bytes": 134,
        "message_lanes": 3,
        "factor_entries": 19,
        "rule_mul_upper": [
          0,
          0,
          0,
          1,
          3,
          7
        ],
        "rule_add_upper": [
          0,
          0,
          0,
          0,
          0,
          0
        ],
        "query_mul_upper": null,
        "query_add_upper": null,
        "admitted": true
      }
    ],
    "pareto": [
      "row_ray_observed_shared"
    ],
    "verification_cells": 264,
    "verification_product_upper": 660,
    "prepared_wire_bytes": 1553,
    "relation_entries": 66,
    "prepared_factor_entries": 170,
    "refused_preparation": [],
    "lp": null,
    "seconds": 0.01691178399778437
  },
  "checks": 3,
  "seconds": 0.01973298600205453
}
Source updates edge_interface_deploy.py, edge_interface_train.py, historical edge_interface_control.py flag only, new edge_interface_shared_control.py. Prior neutral theorem/control remains correct within separate-row offers, complete current ordinary selector includes shared. No Git writes.
