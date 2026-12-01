# Composable Pipeline AUP-ZU3

> **Work in progress:** the Vivado design script `cv_dfx_3_pr.tcl` and the
> constraints are not available yet, so the overlay can't be rebuilt from this
> folder.

## Rebuild overlay

From your Linux terminal run:

```sh
make                          # 4GB board
make AUP_ZU3_DDR4_CONFIG=8    # 8GB board
```

Once the overlay generation is finished, the corresponding bitstream and hwh files are copied to the `overlay` folder.

## Design requirements

The design follows the KV260 composable overlay with these differences:

* Device `xczu3eg-sfvc784-2-e`. The ZU3EG has no URAM:
  * The HLS IP is built with `DEVICE=zynq-us-no-uram`.
  * Set `mem_type` to `block` before sourcing `bdc_dfx.tcl`.
* The Zynq UltraScale+ PS configuration comes from the
  [AUP-ZU3 board repository](https://github.com/Xilinx/AUP-ZU3), and it
  depends on the DDR4 size. `make` passes `AUP_ZU3_DDR4_CONFIG` to Vivado as
  a `-tclargs` argument.
* Video output is the PS DisplayPort. Video input is either the PS (USB
  webcam or file) or a MIPI camera through a `mipi` hierarchy.
* `default_paths.json` defines the `ps_video` and `mipi` paths. Its ports
  must match the AXI4-Stream Switch wiring.
* The `Filter2DApp` and `LutApp` applications expect the `btns_gpio`,
  `switches_gpio` and `leds_gpio` AXI GPIOs.
* The DFX region pblocks must be floorplanned for the ZU3EG.

## Binary File License

Pre-compiled binary files are not provided under an OSI-approved open source license, because Xilinx is incapable of providing 100% corresponding sources.

Binary files are provided under the following [license](LICENSE)

------------------------------------------------------
<p align="center">Copyright&copy; 2026 Advanced Micro Devices, Inc.</p>
