# Captions

## F01

Five native models from the historical StructuralGeo benchmark, with event names taken from case metadata.

`F01_geological_samples`

## F02

Eight original boreholes and the public surface. Shallow known rock cells are shown separately from the wells.

`F02_conditions_3d`, `F02_well_layout`, `F02_well_logs`

## F03

Post-projection states from the archived seed42 A source over 32 Flow steps. Early panels are intermediate-state decodes.

`F03_flow_trajectory_3d`, `F03_flow_trajectory_3d_raw`, `F03_flow_trajectory_features`, `F03_flow_trajectory_sections`, `F03_flow_trajectory_sections_raw`, `F03_step00_raw_section`, `F03_step00_section`, `F03_step04_raw_section`, `F03_step04_section`, `F03_step08_raw_section`, `F03_step08_section`, `F03_step12_raw_section`, `F03_step12_section`, `F03_step16_raw_section`, `F03_step16_section`, `F03_step24_raw_section`, `F03_step24_section`, `F03_step32_raw_section`, `F03_step32_section`

## F04

Four frozen Flow realizations share the public borehole and surface conditions; only the source noise differs.

`F04_realizations_3d`, `F04_realizations_sections`

## F05

The Stage30 lithology lookup yields hard Vp. Cover, lateral and bottom extensions are part of the solver domain.

`F05_codebook`, `F05_extended_physical_domain`, `F05_lithology_to_vp_3d`, `F05_lithology_to_vp_sections`

## F06

Source and receiver positions on the original h grid, with the sealed acquisition elevation, datum and PML.

`F06_acquisition_3d`, `F06_acquisition_top`, `F06_computational_domain`, `F06_single_shot_geometry`

## F07

Computed instantaneous scalar fields in the reference Vp, on a shared symmetric scale within each plate. The h/3 panels are archived observation forward fields.

`F07_wavefield_h_3d`, `F07_wavefield_h_div_3_3d`, `F07_wavefield_h_div_3_sequence`, `F07_wavefield_h_late`, `F07_wavefield_h_overlay`, `F07_wavefield_h_sequence`, `F07_wavefield_h_shot_gather`

## F08

Each model is the endpoint of a full Flow solve. Stage30 updates and R1 attempts and acceptances are recorded separately.

`F08_R1_continuation_seed142`, `F08_R1_continuation_seed142_3d`, `F08_R1_continuation_seed142_Vp`, `F08_R1_continuation_seed42`, `F08_R1_continuation_seed42_3d`, `F08_R1_continuation_seed42_Vp`, `F08_guidance_trajectory_seed142_Vp`, `F08_guidance_trajectory_seed142_sections`, `F08_guidance_trajectory_seed42_3d`, `F08_guidance_trajectory_seed42_Vp`, `F08_guidance_trajectory_seed42_sections`, `F08_guidance_trajectory_seed42_target`

## F09

Effective hard labels for co-registered models. All raw 2 voxels are retained. Interface lines use the single-interval evaluation definition.

`F09_seed142_geology_3d`, `F09_seed142_geology_cutaway`, `F09_seed142_sections`, `F09_seed142_target_3d`, `F09_seed42_error_map`, `F09_seed42_geology_3d`, `F09_seed42_geology_cutaway`, `F09_seed42_interface_overlay`, `F09_seed42_presentation`, `F09_seed42_sections`, `F09_seed42_target_3d`

## F10

Noisy synthetic data and A, B30 and R1 predictions on the same receiver line, using the Stage30 F band, validity mask and shared amplitude scales.

`F10_seed142_heldout_shot01_gathers`, `F10_seed142_heldout_shot01_receiver_plane`, `F10_seed142_heldout_shot01_residuals`, `F10_seed142_heldout_shot01_traces`, `F10_seed42_heldout_shot01_gathers`, `F10_seed42_heldout_shot01_presentation`, `F10_seed42_heldout_shot01_receiver_plane`, `F10_seed42_heldout_shot01_residuals`, `F10_seed42_heldout_shot01_traces`, `F10_seed42_train_shot00_gathers`, `F10_seed42_train_shot00_presentation`, `F10_seed42_train_shot00_receiver_plane`, `F10_seed42_train_shot00_residuals`, `F10_seed42_train_shot00_traces`

## F11

Independent continuous FWI and the D-Flow lithology lookup share the same Vp scale in m/s.

`F11_dflow_velocity_comparison`, `F11_fwi_velocity_comparison`, `F11_fwi_vs_dflow`

## F12

Historical Stage28 post-stack data, impedance, candidate and retained pseudo-wells and A, D and Selected endpoints. Final seismic agreement degrades relative to A.

`F12_classification`, `F12_final_flow_impedance`, `F12_flow_comparison`, `F12_frontend_impedance`, `F12_observed_poststack`, `F12_pseudo_wells_3d`, `F12_selected_conditions`
