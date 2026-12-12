"""CPU-only regressions. Run python3 -B -m unittest discover -s fitters."""

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from .b300_profile_fitter import build_hardware_profile_from_calibrator_json as fit
    from .b300_profile_fitter import _fit_smooth_roofline_exponent
    from .profile_schema_py import HardwareProfile
else:
    from b300_profile_fitter import build_hardware_profile_from_calibrator_json as fit
    from b300_profile_fitter import _fit_smooth_roofline_exponent
    from profile_schema_py import HardwareProfile


class ProfileTest(unittest.TestCase):
    def test_empty_or_partial_has_no_synthetic_measurements(self):
        p = fit(
            {
                "movement_subsystem": {"dma_copy_engines": {"h2d_launch_overhead_us": 100}},
                "calibrated_model_summary": {"s1_bare_isa_ceilings": {"inflight_bytes_per_wave_base": 512}},
            }
        )
        self.assertFalse(p.compute.units)
        self.assertFalse(p.fitted_records)
        for block in ("quota", "memory", "movement", "interconnect", "atomics"):
            self.assertTrue(all(x is None for x in p.to_dict()[block].values()), block)
        self.assertIsNone(p.compute.roofline_lp_exponent)
        self.assertIsNone(p.compute.co_issue_eta_split_wave)
        with TemporaryDirectory() as d:
            path = Path(d) / "empty.json"
            p.save_json(path)
            self.assertEqual(HardwareProfile.load_json(path), p)

    def test_direct_paths_and_units(self):
        p = fit(
            {
                "device_meta": {"driver_reported_l2_bytes": 2048, "calibrated_sm_clock_mhz": 1900},
                "memory_subsystem": {
                    "hierarchy_and_topology": {
                        "detected_hierarchy": {
                            "l2_cache": {"hit_latency_cycles": 40, "total_capacity_bytes": 128},
                            "l1_data_cache": {"capacity_per_sm_bytes": 64},
                        },
                        "probe_telemetry": {
                            "silicon_sm_clock_pre_mhz": 1800,
                            "silicon_sm_clock_post_mhz": 2200,
                        },
                        "memory_paths_latency": {
                            "ld_global_cg_l2_hit_cycles": 300,
                            "ld_global_ca_l1_hit_cycles": 40,
                        },
                    },
                    "access_pattern_matrix": {
                        "contiguous_access": {
                            "element_widths_and_store_policies": {"read_4B_u32_gbps": 123},
                            "deterministic_rw_ratios": {"rw_1to1_total_gbps": 321},
                        }
                    },
                },
                "movement_subsystem": {
                    "dma_engines_and_compute_overlap": {
                        "host_numa_pcie_affinity": {
                            "near_socket_h2d_gbps": 60,
                            "far_socket_h2d_gbps": 50,
                            "per_node_results": [
                                {"numa_node": 1, "pinned_h2d_gbps": 60},
                                {"numa_node": 0, "pinned_h2d_gbps": 50},
                            ],
                        }
                    }
                },
                "interconnect_and_rdma": {
                    "ptx_rdma_and_consistency_boundaries": {
                        "nvlink_ptx_onesided_pingpong": {"one_way_latency_ns": 2222}
                    }
                },
            }
        )
        self.assertEqual(p.quota.l2_cache_total_bytes, 2048)
        self.assertIsNone(p.quota.l1_cache_per_cu_bytes)
        self.assertEqual((p.memory.l1_hit_latency_ns, p.memory.l2_hit_latency_ns), (20, 150))
        self.assertIsNone(p.memory.hbm_peak_bw_1r1w_scalar_gbs)
        self.assertEqual(p.memory.hbm_peak_bw_read_only_scalar_gbs, 123)
        self.assertEqual(p.memory.hbm_peak_bw_1r1w_vec4_gbs, 321)
        self.assertEqual(p.movement.pcie_h2d_numa1_bw_gbs, 60)
        self.assertEqual(p.movement.pcie_h2d_far_socket_bw_gbs, 50)
        self.assertEqual(p.interconnect.p2p_min_latency_us, 2.222)
        self.assertIsNone(p.interconnect.roce_read_lut)

    def test_tensor_work_shape_and_rate_sources(self):
        one = "1sm_m128n128k16.f32.bf16.bf16"
        two = "2sm_m256n256k16.f32.bf16.bf16"
        p = fit(
            {
                "device_meta": {
                    "compute_capability": "10.3a",
                    "sm_count": 4,
                    "warp_size": 32,
                    "supports_tcgen05_i8": False,
                },
                "calibration_environment": {"max_observed_silicon_sm_clock_mhz": 2000},
                "compute_subsystem": {
                    "tensor_core": {
                        "blackwell_tcgen05": {
                            one: {
                                "pipelined_ops_per_cycle_per_sm": 8192,
                                "full_chip_sustained_tflops_or_tops": 50,
                            },
                            two: {
                                "pipelined_ops_per_cycle_per_sm": 8192,
                                "full_chip_sustained_tflops_or_tops": 60,
                                "single_group_drain_cycles": 315,
                                "cta_group_size": 2,
                            },
                        },
                        "warp_mma_sync": {
                            "m16n8k32.f32.e4m3.e4m3.f32": None,
                            "m16n8k32.s32.s8.s8.s32": {"full_chip_sustained_tflops_or_tops": 5},
                        },
                    },
                    "single_instruction_isa": {
                        "fma.rn.f64": {"full_chip_sustained_tops_or_tflops": 1.1},
                        "cvt.rn.f16x2.f32": {
                            "peak_ops_per_cycle_per_sm": 123,
                            "roundtrip_mean_cycles_per_ptx_op": 5,
                        },
                    },
                },
            }
        )
        spec = p.compute.units["mma_bf16"]
        self.assertEqual(spec.mma_tile_mnk, (256, 256, 16))
        self.assertEqual(spec.work_per_wave_inst, 2 * 256 * 256 * 16)
        self.assertEqual(spec.peak_rate_tops_sustained, 60)
        self.assertEqual(spec.peak_rate_tops_burst, 65.536)
        self.assertIsNone(spec.true_latency_ticks)
        self.assertEqual(spec.single_group_drain_cycles, 315)
        self.assertEqual(spec.initiation_interval_lut_by_mnk, {one: 64, two: 128})
        self.assertFalse(p.quota.supports_tcgen05_int8)
        self.assertTrue(p.quota.supports_legacy_warp_imma_int8)
        self.assertNotIn("mma_f32", p.compute.units)
        self.assertNotIn("mma_fp8", p.compute.units)
        self.assertEqual(p.compute.units["vfma_f64"].peak_rate_tops_sustained, 1.1)
        self.assertIsNone(p.compute.units["cvt"].true_latency_ticks)
        self.assertEqual(p.compute.units["cvt"].roundtrip_mean_cycles_per_ptx_op, 5)
        self.assertEqual(HardwareProfile.from_dict(json.loads(json.dumps(p.to_dict()))), p)

    def test_contention_references_and_zero_timing(self):
        p = fit(
            {
                "consistency_and_atomics": {
                    "atomic_operations_four_scenarios": {
                        "address_plan_version": 2,
                        "scenario2_concurrent_non_colliding": {
                            "red.add.u32": {"distributed_distinct_cacheline_gops": 80}
                        },
                        "scenario3_collision_and_contention": {
                            "intersm_hotspot_bucket_sweep": [
                                {
                                    "shared_hotspot_buckets": 64,
                                    "red_add_u32_chipwide_gops": 20,
                                    "atom_add_u32_chipwide_gops": 16,
                                },
                                {"shared_hotspot_buckets": 1, "atom_add_u32_chipwide_gops": 2},
                            ]
                        },
                    }
                },
                "compute_subsystem": {
                    "pipeline_concurrency_matrix": {
                        "cross_warp_specialized": {
                            "fp32_fma__sfu_ex2": {
                                "pipe_a_solo_cycles": 10,
                                "pipe_b_solo_cycles": 0,
                                "combined_cycles": 10,
                                "concurrency_efficiency_eta": 0,
                            },
                            "fp32_fma__int32_add": {
                                "pipe_a_solo_cycles": 10,
                                "pipe_b_solo_cycles": 20,
                                "combined_cycles": 30,
                                "concurrency_efficiency_eta": 0,
                            },
                        }
                    }
                },
            }
        )
        self.assertEqual(p.atomics.single_hotspot_gops, 2)
        self.assertEqual(p.atomics.block_bucket_64way_retention_ratio, 0.25)
        self.assertNotIn("vfma_f32__sfu_exp2", p.compute.co_issue_eta_split_wave)
        self.assertEqual(p.compute.co_issue_eta_split_wave["vfma_f32__ialu_u32"], 0)

    def test_only_address_plan_two_admits_distributed_rates(self):
        atom = {
            "scenario2_concurrent_non_colliding": {
                "red.add.u32": {
                    "distributed_distinct_cacheline_gops": 80,
                    "coalesced_same_line_distinct_word_gops": 160,
                },
                "red.add.f32": {"distributed_distinct_cacheline_gops": 75},
                "atom.add.u32": {"distributed_distinct_cacheline_gops": 60},
            },
            "scenario3_collision_and_contention": {
                "intersm_hotspot_bucket_sweep": [
                    {"shared_hotspot_buckets": 1, "atom_add_u32_chipwide_gops": 2},
                    {"shared_hotspot_buckets": 64, "red_add_u32_chipwide_gops": 20},
                ],
            },
            "scenario4_scope_and_ordering_matrix": {
                "atom.relaxed.gpu": {"uncontended_distributed_gops": 40},
                "atom.acq_rel.sys": {"uncontended_distributed_gops": 10},
            },
        }
        raw = {
            "schema_version": "2.1.0-modular-hal",
            "consistency_and_atomics": {
                "atomic_operations_four_scenarios": atom,
                "fences_and_memory_orderings": {"fence_and_barrier_latencies": {"bar": 8}},
            },
        }
        for version in ("absent", None, 1, "2", 3):
            with self.subTest(version=version):
                if version != "absent":
                    atom["address_plan_version"] = version
                profile = fit(raw)
                rates = profile.atomics
                self.assertIsNone(rates.uncontended_atomic_gops_lut)
                self.assertIsNone(rates.scope_order_retention_lut)
                self.assertIsNone(rates.return_value_retention_ratio)
                self.assertIsNone(rates.stride_cacheline_retention_ratio)
                self.assertIsNone(rates.block_bucket_64way_retention_ratio)
                self.assertEqual(rates.single_hotspot_gops, 2)
                self.assertEqual(rates.fence_cycles_by_scope, {"bar": 8})
                self.assertFalse(profile.fitted_records)

        atom["address_plan_version"] = 2
        profile = fit(raw)
        rates = profile.atomics
        self.assertEqual(rates.uncontended_atomic_gops_lut, {"u32_global": 80, "f32_global": 75})
        self.assertEqual(rates.scope_order_retention_lut, {"gpu__relaxed": 1, "sys__acq_rel": 0.25})
        self.assertEqual(rates.return_value_retention_ratio, 0.75)
        self.assertEqual(rates.stride_cacheline_retention_ratio, 0.5)
        self.assertEqual(rates.block_bucket_64way_retention_ratio, 0.25)
        record, = profile.fitted_records
        self.assertEqual((record.param_name, record.value), ("atomics.block_bucket_64way_retention_ratio", 0.25))

    def test_historical_sample_and_entry_points(self):
        # Selected fields from the 0547 GPU 0 full probe, before address-plan versioning.
        raw = {
            "schema_version": "2.1.0-modular-hal",
            "device_meta": {
                "device_id": 0,
                "name": "NVIDIA B300 SXM6 AC",
                "compute_capability": "10.3a",
                "sm_count": 148,
                "warp_size": 32,
                "calibrated_sm_clock_mhz": 2032.409697,
            },
            "calibration_environment": {"max_observed_silicon_sm_clock_mhz": 2032.487301},
            "compute_subsystem": {
                "single_instruction_isa": {
                    "fma.rn.f32": {
                        "true_latency_cycles": 4.035156,
                        "peak_ops_per_cycle_per_sm": 253.011853,
                        "full_chip_sustained_tops_or_tflops": 74.898288,
                    }
                }
            },
            "memory_subsystem": {
                "hierarchy_and_topology": {
                    "memory_paths_latency": {"ld_global_ca_l1_hit_cycles": 41.129883}
                }
            },
            "consistency_and_atomics": {
                "atomic_operations_four_scenarios": {
                    "scenario2_concurrent_non_colliding": {
                        "red.add.u32": {"distributed_distinct_cacheline_gops": 67.461385}
                    }
                }
            },
        }
        profile = fit(raw)
        self.assertEqual(profile.profile_id, "nvidia_b300_sxm6_ac_103a")
        self.assertAlmostEqual(profile.compute.units["vfma_f32"].peak_rate_tops_burst, 76.108, places=3)
        self.assertEqual(profile.compute.units["vfma_f32"].peak_rate_tops_sustained, 74.898288)
        self.assertAlmostEqual(profile.memory.l1_hit_latency_ns, 41.129883 * 1000 / 2032.409697)
        self.assertIsNone(profile.atomics.uncontended_atomic_gops_lut)
        self.assertEqual(
            [r.param_name for r in profile.fitted_records],
            ["compute.units.vfma_f32.peak_rate_tops_burst", "memory.l1_hit_latency_ns"],
        )

        folder = Path(__file__).resolve().parent
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "sample.json"
            data = json.dumps(raw).encode()
            source.write_bytes(data)
            profile.supplement["input"].update(filename=source.name, sha256=hashlib.sha256(data).hexdigest())
            expected = Path(tmp) / "expected.json"
            profile.save_json(expected)
            for cwd, command in (
                (tmp, [str(folder / "b300_profile_fitter.py")]),
                (folder.parent, ["-m", "fitters.b300_profile_fitter"]),
                (folder, ["-c", "import b300_profile_fitter as f; f.main()"]),
            ):
                with self.subTest(command=command):
                    actual = Path(tmp) / "nested" / "actual.json"
                    subprocess.run(
                        [sys.executable, "-B", *command, "--input", source, "--output", actual],
                        cwd=cwd,
                        check=True,
                        capture_output=True,
                    )
                    self.assertEqual(expected.read_bytes(), actual.read_bytes())
                    actual.unlink()
            self.assertEqual(source.read_bytes(), data)

    def test_roofline_invalid_and_interior(self):
        self.assertEqual(_fit_smooth_roofline_exponent([], 500, 1), (None, None))
        points = [
            {
                "arithmetic_intensity_ops_per_byte": ai,
                "achieved_compute_tflops_or_tops": 1 / math.sqrt(1 + 1 / ai**2),
            }
            for ai in (0.25, 0.5, 1, 2, 4)
        ]
        p, mape = _fit_smooth_roofline_exponent(points, 1000, 1)
        self.assertEqual(p, 2)
        self.assertAlmostEqual(mape, 0)
        self.assertEqual(_fit_smooth_roofline_exponent(points, 1000, 5), (None, None))
        for point in points:
            point["achieved_compute_tflops_or_tops"] = min(1, point["arithmetic_intensity_ops_per_byte"])
        self.assertEqual(_fit_smooth_roofline_exponent(points, 1000, 1), (None, None))

    def test_inflight_model_separate_from_nominal_threshold(self):
        p = fit(
            {
                "memory_subsystem": {
                    "hierarchy_and_topology": {
                        "hbm_littles_law_saturation": {
                            "peak_hbm_read_bw_gbps": 100,
                            "half_bandwidth_inflight_bytes_v_half": 2048,
                            "concurrency_curve": [
                                {"active_warps_chipwide": w, "achieved_hbm_bw_gbps": 100 * w / (w + 10)}
                                for w in (1, 10, 100)
                            ],
                        },
                        "loaded_latency_vs_bandwidth": {"unloaded_hbm_latency_ns": 10},
                    }
                }
            }
        )
        self.assertEqual(p.memory.nominal_bytes_at_half_bandwidth, 2048)
        self.assertEqual(p.memory.littles_law_half_sat_bytes, 1000)
        self.assertAlmostEqual(p.memory.inflight_bytes_per_wave_base, 100)
        self.assertIsNone(p.fitted_records[0].fit_mape_pct)
        self.assertAlmostEqual(p.fitted_records[1].fit_mape_pct, 0)

    def test_bad_clocks_missing_tables_and_nonfinite_input(self):
        raw = {
            "device_meta": {"sm_count": 4, "warp_size": 32, "compute_capability": "10.3a"},
            "calibration_environment": {
                "max_observed_silicon_sm_clock_mhz": 1500,
                "median_sustained_silicon_sm_clock_mhz": 1900,
            },
            "compute_subsystem": {
                "single_instruction_isa": {
                    "fma.rn.f32": {"peak_ops_per_cycle_per_sm": 100, "full_chip_sustained_tops_or_tflops": 1.3}
                },
                "tensor_core": None,
                "sfu_special_functions": None,
            },
            "memory_subsystem": {
                "hierarchy_and_topology": {
                    "memory_paths_latency": {
                        "ld_global_ca_l1_hit_cycles": math.nan,
                        "ld_global_cg_l2_hit_cycles": math.inf,
                    }
                }
            },
            "consistency_and_atomics": {
                "fences_and_memory_orderings": {"fence_and_barrier_latencies": {"test": math.nan}}
            },
            "movement_subsystem": None,
            "interconnect_and_rdma": None,
        }
        p = fit(raw)
        self.assertIsNone(p.quota.active_clock_mhz_burst)
        self.assertIsNone(p.compute.units["vfma_f32"].peak_rate_tops_burst)
        self.assertEqual(p.compute.units["vfma_f32"].peak_rate_tops_sustained, 1.3)
        self.assertIsNone(p.memory.l2_hit_latency_ns)
        self.assertIsNone(p.atomics.fence_cycles_by_scope["test"])
        self.assertTrue(p.supplement["warnings"])
        self.assertEqual(HardwareProfile.from_dict(json.loads(json.dumps(p.to_dict(), allow_nan=False))), p)

    def test_quarantine_legacy_input(self):
        raw = {
            "schema_version": "2.0.0-modular-hal",
            "device_meta": {"sm_count": 10, "warp_size": 32, "compute_capability": "10.3a"},
            "calibration_environment": {"max_observed_silicon_sm_clock_mhz": 2000},
            "compute_subsystem": {
                "single_instruction_isa": {"cvt.rn.f16x2.f32": {"peak_ops_per_cycle_per_sm": 900}}
            },
            "movement_subsystem": {
                "intra_sm_and_async_copy": {
                    "blackwell_tmem_and_clc_movement": {
                        "tmem_ld_32x32b_x16_bytes_per_cycle_sm": 750,
                        "clc_failure_cycles": None,
                    }
                }
            },
        }
        before = fit(raw)
        self.assertIsNone(before.supplement["blackwell_architecture"]["tmem_ld_peak_gbps"])
        self.assertNotIn("cvt", before.compute.units)
        raw["schema_version"] = "2.1.0-modular-hal"
        raw["compute_subsystem"]["single_instruction_isa"]["cvt.rn.f16x2.f32"][
            "peak_ops_per_cycle_per_sm"
        ] = 128
        after = fit(raw)
        self.assertEqual(after.supplement["blackwell_architecture"]["tmem_ld_peak_gbps"], 15000)
        self.assertEqual(after.compute.units["cvt"].peak_rate_tops_burst, 2.56)


if __name__ == "__main__":
    unittest.main()
