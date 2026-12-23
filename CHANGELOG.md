# Changelog

## [1.9.0](https://github.com/t0/rfmux/compare/v1.8.0...v1.9.0) (2026-12-23)


### Features

* **commission:** commission a new CRS board from rfmux ([ca5d6b3](https://github.com/t0/rfmux/commit/ca5d6b3a2a6ae6cefe22b778ce9ffc0ed9812b8b))
* **core:** boards resolve themselves when first used ([79a7587](https://github.com/t0/rfmux/commit/79a7587684cf6b123492056ee3cf41cfe7456e3b))
* **core:** find CRS boards on the local network ([5e70a08](https://github.com/t0/rfmux/commit/5e70a08df7bf249e2cf9b0faeddbe9e4d8429fd0))


### Bug Fixes

* **algorithms:** py_get_pfb_samples runs on any thread ([3e3a84a](https://github.com/t0/rfmux/commit/3e3a84a9e47b2389baf7db7621d881004b50fb5e))
* **core:** close a hardware map's database before removing it ([8433f0a](https://github.com/t0/rfmux/commit/8433f0a53bc0e817d04486efcc3b9240758b516b))
* **core:** keep the mock out of later sessions ([c18fc0f](https://github.com/t0/rfmux/commit/c18fc0fbe21a546afad71015204281c3b2bb6697))
* **core:** share a hardware map's data between threads ([a3ccc66](https://github.com/t0/rfmux/commit/a3ccc6686c9f6db208788f7c76e18270d67ea02e))


### Performance Improvements

* **core:** insert a module's channels in bulk ([fa1a88b](https://github.com/t0/rfmux/commit/fa1a88bcf52b80fc11660dfd85a9e640260715f8))

## [1.8.0](https://github.com/t0/rfmux/compare/v1.7.0...v1.8.0) (2026-12-01)


### Features

* **firmware:** add firmware discover subcommand to display CRS beacons ([63f67f1](https://github.com/t0/rfmux/commit/63f67f17b6f2b1d72805bba76e7c5cffbf3cf4b7))
* **firmware:** capture v1.7.1. ([5fa21ec](https://github.com/t0/rfmux/commit/5fa21ecc7680c2ab887ba22506388618aa5780ac))
* **firmware:** discover runs on Windows ([743228c](https://github.com/t0/rfmux/commit/743228c4a63906d11d9696bbabe63606e1c6a50b))
* **parser:** --cic1, the 100 GbE CIC1 stream ([3fae4b0](https://github.com/t0/rfmux/commit/3fae4b09ed28f0a5d171a888658025fbf753e648))
* **parser:** Parse AUX_SMA flag into dirfiles and text dump ([9e75411](https://github.com/t0/rfmux/commit/9e75411cf3cec3754b9d3c62b83f813191fb0096))
* **qc:** move from PDF to HTML deliverables ([bcbc2a4](https://github.com/t0/rfmux/commit/bcbc2a4a2fe8d7d07186f22cac3c5ef4880ad058))
* **tools:** rfmux monitor starts read only; stress test is a mode ([c25ba90](https://github.com/t0/rfmux/commit/c25ba90f28af483b54dbc09ec16aad65856d4f7a))
* **tools:** rfmux monitor, a board power and thermal monitor ([38cd987](https://github.com/t0/rfmux/commit/38cd9878c6383d3f905be0e9a5299fd4d908fa5d))


### Bug Fixes

* **fastrxd:** read packets wherever the NIC splits them ([8b0dc85](https://github.com/t0/rfmux/commit/8b0dc85d341bfb750fda0d24eca6e47bd53e101d))
* **fastrxd:** return what fits to the FILL ring; test on a veth pair in CI ([b1f3960](https://github.com/t0/rfmux/commit/b1f3960dd78ac6fcde57b1cdddbc90827fa219c2))
* **firmware:** reflash-mmc and the other board commands run on Windows ([4c1b211](https://github.com/t0/rfmux/commit/4c1b2117a366cea91dcc019b5af46bfa91b5d8a0))
* **firmware:** reflash-mmc: check hashes before using cached git-lfs downloads ([7e59234](https://github.com/t0/rfmux/commit/7e592342badee47221cd7095342617199c0ad2d4))
* **firmware:** the xmodem progress bar counts bytes, as the others do ([0199a04](https://github.com/t0/rfmux/commit/0199a0488c07433ec815404a1727d5fc1a7fb421))
* **periscope:** clamp slightly negative cable lengths to 0 ([3e373e7](https://github.com/t0/rfmux/commit/3e373e759a78f39b9a6bcc4740f747d045899ddb))
* **streamer:** receive_batch returns what has arrived on macOS and Windows ([bf4e5d5](https://github.com/t0/rfmux/commit/bf4e5d5c12cf735f650aa2bad8984dc5574c0b59))


### Documentation

* **agents:** rough test counts that never need updating ([352ca4b](https://github.com/t0/rfmux/commit/352ca4baae7eaf9fae0a9bf253ea2eef4233ed8c))
* **guides:** add rfmux monitor to the getting-started guide ([4739939](https://github.com/t0/rfmux/commit/47399398268af382be95dea9244c9a31fd8f49b9))

## [1.7.0](https://github.com/t0/rfmux/compare/v1.6.0...v1.7.0) (2026-10-13)


### Features

* **algorithms:** crs.measure_df_calibrations; bias_kids fit_method, ([efb4407](https://github.com/t0/rfmux/commit/efb44075e15dd0421b5cc7dfe81ce641ef3fbfc2))
* **build:** the docs ship in the wheel, so a PyPI install has them in the Jupyter session ([3b436d5](https://github.com/t0/rfmux/commit/3b436d501f3e5874fa814966cd40c61f019c13f3))
* **core:** `rfmux.core.channels`, the channel and per-module range ([adb23df](https://github.com/t0/rfmux/commit/adb23dfa4f78f83c74d3cc01801dd3e932412cd6))
* **docs:** adds a guide for the new firmware upgrade method ([#157](https://github.com/t0/rfmux/issues/157)) ([c411796](https://github.com/t0/rfmux/commit/c411796a1959aeea059fcad3df27f11b3b729619))
* **fastrx:** adds "rfmux fastrx bench" tool, which is almost useless ([8cba71d](https://github.com/t0/rfmux/commit/8cba71d38003057b05c739c45d208e2976f985ce))
* **fastrx:** Adds AF_XDP "very fast" receiver path ([336aa0b](https://github.com/t0/rfmux/commit/336aa0bbe6db5c3f48e33b5dbcf123e423d07c91))
* **fastrx:** fastrxd: attempt to deepen UMEM RX ring on startup ([822b987](https://github.com/t0/rfmux/commit/822b987542a472c0383b1166df99cc54b235596a))
* **fastrx:** integrate fastrx into CI/CD builds on Linux ([2b2df65](https://github.com/t0/rfmux/commit/2b2df65ea2f3b9d5c49fc3fd8a3baf017cb932e4))
* **fastrx:** performance optimizations ([fd8401f](https://github.com/t0/rfmux/commit/fd8401faf7d2780131baff3b9cccb76cad3a936d))
* **fastrx:** play nice with multi-module streams ([dcc470e](https://github.com/t0/rfmux/commit/dcc470ee1e4ed244b9c5cd049a64a6c29d41544e))
* **fastrx:** use "channels" instead of "pipes" to specify capture geometry ([e370c5f](https://github.com/t0/rfmux/commit/e370c5f5c4de8783a57a75d9ea1a746088cdd5f0))
* **firmware:** add --crate option to target a crate serial number ([5bc1777](https://github.com/t0/rfmux/commit/5bc1777544c15c4973c670f924eacd2727a3f94e))
* **firmware:** add "firmware write-backplane-eeprom" and "read-backplane-eeprom" commands ([a628e45](https://github.com/t0/rfmux/commit/a628e45834dd36a7e2f92030e637ce3e3f5317f5))
* **firmware:** add crate model FRU fields for write-backplane-eeprom ([c49949c](https://github.com/t0/rfmux/commit/c49949cc36004ad8755a65c26b2c3a6dd43b8ce9))
* **firmware:** allow branches in "rfmux firmware list" and friends ([a9118f5](https://github.com/t0/rfmux/commit/a9118f570a501154d528f72cd92e74ca4cf7293d))
* **firmware:** allows verbs to be chained ([d05b63c](https://github.com/t0/rfmux/commit/d05b63c9b4798c85798e7fe4525d0d4df90ed105))
* **firmware:** Firmware r1.7.0 ([#103](https://github.com/t0/rfmux/issues/103)) ([1c15575](https://github.com/t0/rfmux/commit/1c1557505589fa810c7047e29d99037e8e92b581))
* **firmware:** teach "rfmux firmware" command to fetch releases ([cdb2ff7](https://github.com/t0/rfmux/commit/cdb2ff708889286116666df9dce543b26ce0c479))
* **mock:** a bifurcated resonance is hysteretic ([#136](https://github.com/t0/rfmux/issues/136)) ([8749277](https://github.com/t0/rfmux/commit/87492773aff9fec71ef11fa5ad7020c9c44165e1))
* **mock:** a bifurcated resonance is hysteretic ([#136](https://github.com/t0/rfmux/issues/136)) ([8749277](https://github.com/t0/rfmux/commit/87492773aff9fec71ef11fa5ad7020c9c44165e1))
* **mock:** a pulsed resonator rings down, tones sharing a resonator shift its resonance ([eb1c7d8](https://github.com/t0/rfmux/commit/eb1c7d81f09c1adce2bdf497899aba2ba4d25b08))
* **mock:** the first mock server on a host listens at a fixed port, so serial MOCK or 0000 reaches the mock already running ([31ef995](https://github.com/t0/rfmux/commit/31ef9956e6e3267902b97189300e370af3d74b45))
* **mock:** TLS 1/f frequency wander, block-generated slow stream, PFB ([efb4407](https://github.com/t0/rfmux/commit/efb44075e15dd0421b5cc7dfe81ce641ef3fbfc2))
* **parser:** dirfile: demultiplex using PHASE and LINCOM, not MPLEX ([ddd6849](https://github.com/t0/rfmux/commit/ddd6849b8ef8f8b83e5eaf5df6cf3301c8fa204e))
* **parser:** extend -c option to support per-module channel selection ([fb3b269](https://github.com/t0/rfmux/commit/fb3b269b8cb939ac015d88cf9f43745dac2c0ea2))
* **periscope:** a multisweep re-run on the fitted frequencies centres each power's sweep on its own fit ([3b436d5](https://github.com/t0/rfmux/commit/3b436d501f3e5874fa814966cd40c61f019c13f3))
* **periscope:** an IQ Plane tab in the pulse capture panel draws the pulse as points over the tuning sweep and its bias point, in every view ([3b436d5](https://github.com/t0/rfmux/commit/3b436d501f3e5874fa814966cd40c61f019c13f3))
* **periscope:** app-wide zoom, flow-layout toolbars, Bias KIDs dialog ([efb4407](https://github.com/t0/rfmux/commit/efb44075e15dd0421b5cc7dfe81ce641ef3fbfc2))
* **periscope:** Control mode edits each displayed channel's tone ([#148](https://github.com/t0/rfmux/issues/148)) ([3f1074e](https://github.com/t0/rfmux/commit/3f1074e1e49e06264e0f4fdea552a0176bf9db76))
* **periscope:** Dark Mode dresses the whole window, not only the plots, ([1daf706](https://github.com/t0/rfmux/commit/1daf706a02a1a1ca9ce781c1c8931bc3f2ee5172))
* **periscope:** periscope --install-desktop adds Periscope to the application menu and to Open With for HDF5 files, on Linux and Windows ([31ef995](https://github.com/t0/rfmux/commit/31ef9956e6e3267902b97189300e370af3d74b45))
* **periscope:** pulse capture IQ plane, dialog memory, per-power multisweep re-run, docs in the Jupyter session ([3b436d5](https://github.com/t0/rfmux/commit/3b436d501f3e5874fa814966cd40c61f019c13f3))
* **periscope:** the IQ Plane tab picks the stream in both mode ([#142](https://github.com/t0/rfmux/issues/142)) ([21942f0](https://github.com/t0/rfmux/commit/21942f08def484de7fd2120b735a2a8215b68cd4))
* **periscope:** the network analysis and multisweep dialogs remember their fields between opens, saved once they parse; the amplitude generator defaults to -65 to -40 dBm ([3b436d5](https://github.com/t0/rfmux/commit/3b436d501f3e5874fa814966cd40c61f019c13f3))
* **periscope:** the repository's guides, installation page and release notes are provisioned into the Jupyter session, flat, beside the reference notebooks ([3b436d5](https://github.com/t0/rfmux/commit/3b436d501f3e5874fa814966cd40c61f019c13f3))
* **periscope:** the Settings dialog has a per-channel table, and Export Config and Load Config take the toolbar's place of the CSV export ([3e77311](https://github.com/t0/rfmux/commit/3e77311503e077fb739413f4d3dedc0419af8faf))
* **pulse_capture:** pulse capture engine, dual-stream capture and Periscope panel ([efb4407](https://github.com/t0/rfmux/commit/efb44075e15dd0421b5cc7dfe81ce641ef3fbfc2))
* **pulse_capture:** the capture stores each channel's tuning record ([adb23df](https://github.com/t0/rfmux/commit/adb23dfa4f78f83c74d3cc01801dd3e932412cd6))
* **pulse-capture:** a capture configured through PulseCaptureConfig records its whole config in metadata/trigger_config; write_trigger_config writes a trigger config file and read_trigger_config loads either kind ([3e77311](https://github.com/t0/rfmux/commit/3e77311503e077fb739413f4d3dedc0419af8faf))
* **pulse-capture:** a channel can be recorded without triggering on it, or given its own threshold σ and end σ; each pulse records the sigmas its channel ran with ([3e77311](https://github.com/t0/rfmux/commit/3e77311503e077fb739413f4d3dedc0419af8faf))
* **pulse-capture:** each channel's noise training record is kept in the capture file, five max-pulse lengths nearest the capture, and listed under the channel in the pulse tree ([3b436d5](https://github.com/t0/rfmux/commit/3b436d501f3e5874fa814966cd40c61f019c13f3))
* **pulse-capture:** Instructions for how to read a fastrx recording, and routine for writing synthetic ones ([#147](https://github.com/t0/rfmux/issues/147)) ([ab757bc](https://github.com/t0/rfmux/commit/ab757bcfb2429785664ba25fd94791b2f5a05cd9))
* **pulse-capture:** max pulse defaults to 50 ms ([3b436d5](https://github.com/t0/rfmux/commit/3b436d501f3e5874fa814966cd40c61f019c13f3))
* **pulse-capture:** per-channel trigger settings, and trigger configs saved to and loaded from HDF5 ([#152](https://github.com/t0/rfmux/issues/152)) ([3e77311](https://github.com/t0/rfmux/commit/3e77311503e077fb739413f4d3dedc0419af8faf))
* **qc:** enable QC runs in wheel installs ([cce096a](https://github.com/t0/rfmux/commit/cce096a25a57e9c69a98131b5eb5e740790ee25c))
* **record:** 100G captures: the channel stream, the parser and the pulse capture on one IRIG axis, recorded by one command ([adb23df](https://github.com/t0/rfmux/commit/adb23dfa4f78f83c74d3cc01801dd3e932412cd6))
* **record:** Data products in the record dialog: the TOD HDF5 (converted after the run at less than real time, typically about 20%) and a merge into the pulse file, each usable without a pulse capture ([31ef995](https://github.com/t0/rfmux/commit/31ef9956e6e3267902b97189300e370af3d74b45))
* **record:** one Units setting ("I,Q voltages" or "df/diss units") for the pulse and TOD files; a merge refuses files stored in different units ([31ef995](https://github.com/t0/rfmux/commit/31ef9956e6e3267902b97189300e370af3d74b45))
* **record:** the record dialog has the per-channel table, Export Config and Load Config, and rfmux record --config FILE takes a trigger config on the command line ([3e77311](https://github.com/t0/rfmux/commit/3e77311503e077fb739413f4d3dedc0419af8faf))
* **record:** the run's time-ordered data as one HDF5 file, in the capture's units ([#151](https://github.com/t0/rfmux/issues/151)) ([31ef995](https://github.com/t0/rfmux/commit/31ef9956e6e3267902b97189300e370af3d74b45))
* **review:** the Channel TOD View tab draws a channel's slow and fast streams from an overview, filling in as you zoom, with a zoom box, Prev and Next, and the Units choice ([31ef995](https://github.com/t0/rfmux/commit/31ef9956e6e3267902b97189300e370af3d74b45))
* **review:** the review tree lists Pulses, TOD, Tuning and Metadata, the metadata group's attributes, and each channel's calibration; axis labels use SI units ([31ef995](https://github.com/t0/rfmux/commit/31ef9956e6e3267902b97189300e370af3d74b45))
* **streamer:** PFB stream through the C++ receiver (pop_pfb_batch) and a ([efb4407](https://github.com/t0/rfmux/commit/efb44075e15dd0421b5cc7dfe81ce641ef3fbfc2))
* **tools:** `rfmux fastrx overlay`, `overlay-dirfile` and `merge`; ([adb23df](https://github.com/t0/rfmux/commit/adb23dfa4f78f83c74d3cc01801dd3e932412cd6))


### Bug Fixes

* **algorithms:** take_netanal's clipping warning compares the comb's ([efb4407](https://github.com/t0/rfmux/commit/efb44075e15dd0421b5cc7dfe81ce641ef3fbfc2))
* **bias_kids:** the board turns samples by minus the ADC phase; the chosen ([efb4407](https://github.com/t0/rfmux/commit/efb44075e15dd0421b5cc7dfe81ce641ef3fbfc2))
* **fastrxd:** require zero-copy, size it from the driver, and zero the rings ([0e8c6fd](https://github.com/t0/rfmux/commit/0e8c6fd9e856b8da43287e5fb8af3a5481077b19))
* **fastrx:** HUD: don't detrend spectra ([e46fc41](https://github.com/t0/rfmux/commit/e46fc412761e44b2f4a9bf8fee1d45bbc8b0657c))
* **fastrx:** HUD: fix RMS calculation in status line ([821995b](https://github.com/t0/rfmux/commit/821995b2122688faea04d12255341c7112d3fb28))
* just include [firmware] dependencies in build ([462e021](https://github.com/t0/rfmux/commit/462e0212098374763db5989475fd34ccb4907d90))
* **mock:** a biased tone at 0 Hz or far below every resonator no longer stops the stream ([3f1074e](https://github.com/t0/rfmux/commit/3f1074e1e49e06264e0f4fdea552a0176bf9db76))
* **mock:** mock timestamps carry the second of day without rolling over; each mock board listens as soon as it is bound, and on Windows a second mock cannot share the fixed port ([31ef995](https://github.com/t0/rfmux/commit/31ef9956e6e3267902b97189300e370af3d74b45))
* **mock:** the compiled surface impedance uses the permeability of free space ([#137](https://github.com/t0/rfmux/issues/137)) ([4ab3236](https://github.com/t0/rfmux/commit/4ab32360e0631b8718b164d53ae8c26f88ef1b19))
* **mock:** the DAC phase is stored apart from the ADC phase and rotates the tone ([3f1074e](https://github.com/t0/rfmux/commit/3f1074e1e49e06264e0f4fdea552a0176bf9db76))
* **overlay:** a hertz channel without its df calibration is refused instead of being written in volts under a hertz label ([31ef995](https://github.com/t0/rfmux/commit/31ef9956e6e3267902b97189300e370af3d74b45))
* **periscope:** a plot column keeps no stretch once its mode is unticked ([3f1074e](https://github.com/t0/rfmux/commit/3f1074e1e49e06264e0f4fdea552a0176bf9db76))
* **periscope:** Export follows the tab by name after the new tab shifted the indices ([3b436d5](https://github.com/t0/rfmux/commit/3b436d501f3e5874fa814966cd40c61f019c13f3))
* **periscope:** flagged pulse rows are tinted against the tree's palette, so they read on a light window theme ([3b436d5](https://github.com/t0/rfmux/commit/3b436d501f3e5874fa814966cd40c61f019c13f3))
* **periscope:** loading a multisweep file no longer writes the NCO to ([adb23df](https://github.com/t0/rfmux/commit/adb23dfa4f78f83c74d3cc01801dd3e932412cd6))
* **periscope:** normalise multisweep traces at their lowest frequency, so ([8749277](https://github.com/t0/rfmux/commit/87492773aff9fec71ef11fa5ad7020c9c44165e1))
* **periscope:** the blocking DAC-scale fetch waits for its thread, which ([20944a0](https://github.com/t0/rfmux/commit/20944a0a53dcdec9ada64a86a1fbe7688c1c7402))
* **periscope:** the Jupyter server opens on the port Jupyter took ([#144](https://github.com/t0/rfmux/issues/144)) ([e934c97](https://github.com/t0/rfmux/commit/e934c97c05a2763c8b6ad491fb3c03e3f1d3ed50))
* **periscope:** the network analysis re-run dialog finds the main window wherever the panel is docked, so the DAC scale no longer goes missing on a re-run ([3b436d5](https://github.com/t0/rfmux/commit/3b436d501f3e5874fa814966cd40c61f019c13f3))
* **pulse_capture:** the slow stream's CIC group delay is taken out ([adb23df](https://github.com/t0/rfmux/commit/adb23dfa4f78f83c74d3cc01801dd3e932412cd6))
* **qc:** ship missing pytest.ini needed for "rfmux qc" invocation ([22b1d47](https://github.com/t0/rfmux/commit/22b1d47d0f7b262bb93f3adf620c2939b7466a16))
* **record:** enable the channel streamer in whole pipelines ([#135](https://github.com/t0/rfmux/issues/135)) ([20944a0](https://github.com/t0/rfmux/commit/20944a0a53dcdec9ada64a86a1fbe7688c1c7402))
* **record:** the loopback interface is listed with interface labels, and an unreachable board is named, with the mock hint only for a mock serial ([31ef995](https://github.com/t0/rfmux/commit/31ef9956e6e3267902b97189300e370af3d74b45))
* **record:** the parser's interface list offers every interface, the 100G one included ([3b436d5](https://github.com/t0/rfmux/commit/3b436d501f3e5874fa814966cd40c61f019c13f3))
* **review:** an event draws the fast stream under the slow ([31ef995](https://github.com/t0/rfmux/commit/31ef9956e6e3267902b97189300e370af3d74b45))
* **review:** review launches through the tools entry point and contacts no board when offline ([31ef995](https://github.com/t0/rfmux/commit/31ef9956e6e3267902b97189300e370af3d74b45))
* **session:** a metadata write that fails leaves session_metadata.json as it was ([3e77311](https://github.com/t0/rfmux/commit/3e77311503e077fb739413f4d3dedc0419af8faf))
* **streamer:** apply_streamer_config enables the PFB streamer at stage 6 ([efb4407](https://github.com/t0/rfmux/commit/efb44075e15dd0421b5cc7dfe81ce641ef3fbfc2))
* **tests:** the GUI test crash fixed at its cause, and the suite trimmed to what it pins ([#149](https://github.com/t0/rfmux/issues/149)) ([1b57d3d](https://github.com/t0/rfmux/commit/1b57d3d7cd832a31d24b1fbbbc44fd8a18db23dc))
* **tests:** the silent-module test feeds a backlog, not a timed pump ([89e8645](https://github.com/t0/rfmux/commit/89e8645f2d3ede1d05fd09084a28c755b6b158c6))


### Documentation

* pulse capture guide with screenshots, two executed jupytext demo ([efb4407](https://github.com/t0/rfmux/commit/efb44075e15dd0421b5cc7dfe81ce641ef3fbfc2)), closes [#78](https://github.com/t0/rfmux/issues/78)
* restore the R1.5 release notes walkthrough to the reference notebooks ([3b436d5](https://github.com/t0/rfmux/commit/3b436d501f3e5874fa814966cd40c61f019c13f3))
* the 100G captures guide; pulse capture guide and both demo ([adb23df](https://github.com/t0/rfmux/commit/adb23dfa4f78f83c74d3cc01801dd3e932412cd6))

## [1.6.0](https://github.com/t0/rfmux/compare/v1.5.0...v1.6.0) (2026-07-15)


### Features

* **cli:** add a "rfmux" command-line interface delegating to subcommands ([3d2bd7e](https://github.com/t0/rfmux/commit/3d2bd7e881c21a8effeffcf488164613945b31ff))
* **firmware:** adds "firmware" command ([b712057](https://github.com/t0/rfmux/commit/b7120572f5b4ec8a1604160a23212e3a234d3185))
* **qc:** Add new QC framework ([f48d4ba](https://github.com/t0/rfmux/commit/f48d4badea22ad95755c2fc92a49173a1a7e892d))
* **qc:** replace test/run_qc.py with "rfmux qc" command ([783e9f3](https://github.com/t0/rfmux/commit/783e9f3abdd9554b7062001b7563730db89c84d3))


### Bug Fixes

* **qc:** add start time and duration of each test to the QC report ([f440ace](https://github.com/t0/rfmux/commit/f440ace2fb0b8f01012c9340f845ab6f729bd58b))
* **qc:** dip issue in test_dac_passband caused by indexing mistake ([54ae1bb](https://github.com/t0/rfmux/commit/54ae1bbe7eda793b0a1e2e407a34830aadeed246))
* **qc:** squash BeautifulSoup deprecation warning ([db06488](https://github.com/t0/rfmux/commit/db0648855d144eb20566503e65652f43bc9312fd))
* **qc:** update housekeeping measurements and limits to match up-to-date HW, FW ([4488d80](https://github.com/t0/rfmux/commit/4488d800443b7a074694ee48e3c2b152099be4b1))
* **qc:** update the xfail tests to current reporting standard ([a964736](https://github.com/t0/rfmux/commit/a9647364537a2a66fae00b571c5b23de40752341))

## [1.5.0](https://github.com/t0/rfmux/compare/v1.4.1...v1.5.0) (2026-07-03)


### Features

* **firmware:** release r1.6.1 ([1c48813](https://github.com/t0/rfmux/commit/1c488135e8c0d7acfef7193615dd0340fd145f12))
* **firmware:** release r1.6.1rc1 ([217c184](https://github.com/t0/rfmux/commit/217c184e58d0467c4a25912e76c341993f192b7b))
* **firmware:** release r1.6.1rc2 ([1e8c498](https://github.com/t0/rfmux/commit/1e8c4980ea11d0c6dad0bedb31ce8c05c2bed723))
* **mts:** Add multi-tile sync and determinstic NCO phase relationships ([217c184](https://github.com/t0/rfmux/commit/217c184e58d0467c4a25912e76c341993f192b7b))


### Bug Fixes

* **dan:** correct set_amplitude_limit unit conversion ([1e8c498](https://github.com/t0/rfmux/commit/1e8c4980ea11d0c6dad0bedb31ce8c05c2bed723))
* **streamer:** update libfmt to avoid MacOS build regression ([0f65b6b](https://github.com/t0/rfmux/commit/0f65b6b3dad6a3b778ff1965c43ad1e2f9bfc29f))

## [1.4.1](https://github.com/t0/rfmux/compare/v1.4.0...v1.4.1) (2026-02-18)


### Bug Fixes

* **parser:** correct _timebase field to use SS_PER_SECOND (156.25e6), not 125e6 ([0ae9131](https://github.com/t0/rfmux/commit/0ae9131b5d1cab57d9ef6bfb55d1bf0f8e1194d8))
* **parser:** don't use 0-indexed numbers when printing channel or module ([07afa47](https://github.com/t0/rfmux/commit/07afa473ff667cd803e6dd6964105e5bbb56df04))


### Performance Improvements

* **parser, streamer:** use __array__ API instaed of pkt.samples ([fdfa295](https://github.com/t0/rfmux/commit/fdfa2956ced1ac9cce4797ce8fa6a7a141358015))
* **parser:** when striping packets to disk, use gd.putdata repeatedly ([23257ae](https://github.com/t0/rfmux/commit/23257aee484b9b5e533e58a04de5fd651af30da0))

## [1.4.0](https://github.com/t0/rfmux/compare/v1.3.2...v1.4.0) (2026-02-17)


### Features

* **Channel Noise collection:** Implemented direct collection of noise spectra for selected channels from the main window.  ([#63](https://github.com/t0/rfmux/issues/63)) ([5c5ee4c](https://github.com/t0/rfmux/commit/5c5ee4c8c71a8ae4cbb9eabbdf25ae100038aa2c))
* **firmware:** release r1.6.0 ([81a0b26](https://github.com/t0/rfmux/commit/81a0b26ba234a2d55e5013e210644df491d575d7))
* **firmware:** release r1.6.0rc3 ([fcfdb2a](https://github.com/t0/rfmux/commit/fcfdb2a4597e7b4c35877580fd5a2da87c1d8fd6))
* **firmware:** replace r1.6.0rc1 with r1.6.0rc2 ([2a29b1c](https://github.com/t0/rfmux/commit/2a29b1c57eca4ececaa2c22520a09314c2f16ba8))
* **Pfb streamer periscope:** Script to run pfb streamer using firmware v1.6.0 and beyond ([#74](https://github.com/t0/rfmux/issues/74)) ([ad27431](https://github.com/t0/rfmux/commit/ad27431537c8d2c20b13f76e2198312ebd032479))
* **set_aux_sma_mode:** allow aux SMA to drive IRIG-B test-mode timestamps ([fcfdb2a](https://github.com/t0/rfmux/commit/fcfdb2a4597e7b4c35877580fd5a2da87c1d8fd6))
* **timestamp:** add _set_timestamp call for test-mode IRIG-B ([fcfdb2a](https://github.com/t0/rfmux/commit/fcfdb2a4597e7b4c35877580fd5a2da87c1d8fd6))
* **timestamp:** add "set time" functionality in test-mode IRIG-B encoder ([fcfdb2a](https://github.com/t0/rfmux/commit/fcfdb2a4597e7b4c35877580fd5a2da87c1d8fd6))
* **timestamp:** allow timestamp input via SMA_AUX ([fcfdb2a](https://github.com/t0/rfmux/commit/fcfdb2a4597e7b4c35877580fd5a2da87c1d8fd6))
* **wheels:** add arm64 wheels for MacOS and Linux; build wheels on PR ([1e727f6](https://github.com/t0/rfmux/commit/1e727f6143deed8a0fe2351b19449c9f027cd726))


### Bug Fixes

* **docstring:** fix set_decimation / get_decimation docstrings ([81a0b26](https://github.com/t0/rfmux/commit/81a0b26ba234a2d55e5013e210644df491d575d7))
* **dump_housekeeping:** support rev2 and earlier CRS hardware that ([2a29b1c](https://github.com/t0/rfmux/commit/2a29b1c57eca4ececaa2c22520a09314c2f16ba8))
* **ergonomics:** when _receiver isn't imported, emit a helpful message ([8d47bb1](https://github.com/t0/rfmux/commit/8d47bb10c56600bf289312ca7fd4ea3ceccc6a15))
* **high banking:** high-bank modules often need -4 offsets applied when indexing into firmware ([fcfdb2a](https://github.com/t0/rfmux/commit/fcfdb2a4597e7b4c35877580fd5a2da87c1d8fd6))
* **parser:** correct missing pygetdata import ([bdfd930](https://github.com/t0/rfmux/commit/bdfd93093e048df377da641d27bbde71f6a80bad))
* **parser:** correct timestamp message generation (c++ churn) ([4004220](https://github.com/t0/rfmux/commit/4004220eb180aed54c7f35e29709c85ea619c31f))
* **parser:** don't require pygetdata as a top-level dependency ([c2a94dd](https://github.com/t0/rfmux/commit/c2a94dd3c03e8ef12486f153a80c4ee0022559da))
* **parser:** PFB mode: when reporting slot allocations, use 1-indexed channels ([e0fd263](https://github.com/t0/rfmux/commit/e0fd2638162399f51e9310a92daad0de7570e232))
* **pfb_streamer:** fix field swap between version and mode ([2a29b1c](https://github.com/t0/rfmux/commit/2a29b1c57eca4ececaa2c22520a09314c2f16ba8))
* **pfb_streamer:** PFB packets now contain 1000 I/Q samples, rather than ([2a29b1c](https://github.com/t0/rfmux/commit/2a29b1c57eca4ececaa2c22520a09314c2f16ba8))
* **streamer:** bump bandwidth derating from 0.5 to 0.8 ([fcfdb2a](https://github.com/t0/rfmux/commit/fcfdb2a4597e7b4c35877580fd5a2da87c1d8fd6))
* **streamer:** export PFB_PACKET_SIZE in rfmux.streamer and ._receiver ([7a20d29](https://github.com/t0/rfmux/commit/7a20d2996f11bb5aaf6b4b0835c86a9c6049c4c6))
* **streamer:** release on-board GIL during get_samples and get_pfb_samples calls ([81a0b26](https://github.com/t0/rfmux/commit/81a0b26ba234a2d55e5013e210644df491d575d7))
* **streamer:** update maximum PFB packet length to match 1.6.0rc2 firmware ([35cef8d](https://github.com/t0/rfmux/commit/35cef8dd28a6733fad5f71df87e8bf7fb277758e))
* **streamer:** validate bandwidth derating is between 0.5 and 1.0. ([fcfdb2a](https://github.com/t0/rfmux/commit/fcfdb2a4597e7b4c35877580fd5a2da87c1d8fd6))
* **timestamp:** teach encoder how to serialize "C" field ([fcfdb2a](https://github.com/t0/rfmux/commit/fcfdb2a4597e7b4c35877580fd5a2da87c1d8fd6))
* **wheel:** don't install libfmt collateral in wheel files ([aadff78](https://github.com/t0/rfmux/commit/aadff781f383cf23556aaadac0d6cb8ae38b0a18))
* **wheel:** don't use -march=native - this makes wheels less portable ([746d2f3](https://github.com/t0/rfmux/commit/746d2f33839fce862cabdfa818d526d7b46b7a8f))

## [1.3.2](https://github.com/t0/rfmux/compare/v1.3.1...v1.3.2) (2026-01-12)


### Bug Fixes

* **virtual-enviornment:** Addding the command to create a virtual environment before installation ([#70](https://github.com/t0/rfmux/issues/70)) ([225fb06](https://github.com/t0/rfmux/commit/225fb0623cc19d24ea834cbc44bcb23d8e8a6d8c))

## [1.3.1](https://github.com/t0/rfmux/compare/v1.3.0...v1.3.1) (2026-01-12)


### Bug Fixes

* **updated-build-logic:** updated the logic to trigger build once release please PR is merged ([#68](https://github.com/t0/rfmux/issues/68)) ([992a1d5](https://github.com/t0/rfmux/commit/992a1d591583a813fe78135235aac2064554fff5))

## [1.3.0](https://github.com/t0/rfmux/compare/v1.2.1...v1.3.0) (2026-01-12)


### Features

* release firmware r1.6.0rc1 ([6f34104](https://github.com/t0/rfmux/commit/6f3410464254fe2eb91065f00e3e05f3dc2363a8))


### Bug Fixes

* **including-build-in-realease-file:** Release and build ([#64](https://github.com/t0/rfmux/issues/64)) ([4993369](https://github.com/t0/rfmux/commit/4993369ce24dadea2279d00b563cf2e56e9c1ef7))


### Documentation

* consolidate and reorganize documentation ([5940f86](https://github.com/t0/rfmux/commit/5940f866b3388c991a1fa9a5bdc0bb3a91522a32))
* when writing flash, note that it must be unmounted first (Mint, Ubuntu) ([12a258b](https://github.com/t0/rfmux/commit/12a258b50b94b66f53853cc86a3a3bb4a25e2c11))

## [1.2.1](https://github.com/t0/rfmux/compare/v1.2.0...v1.2.1) (2026-01-08)


### Bug Fixes

* _auto_bias_kids: mock CRS calls are now asynchronous and need to be awaited ([cdfc5a5](https://github.com/t0/rfmux/commit/cdfc5a5119b67fc34ef0f4ccb57edcdaafcf3b11))
* mock UDP streamer: don't reset sequence numbers when decimation changes ([5007e83](https://github.com/t0/rfmux/commit/5007e8331cfa7ec92f94e5ad91d0071c2eafd012))
* remove duplicate (identical) MockCRS._auto_bias_kids ([36cb46d](https://github.com/t0/rfmux/commit/36cb46d3ea44440a81e00c6a6413b150d3cde637))

## 1.2.0 (2026-01-06)


### Features

* **manual-trigger-release-please:** manual trigger ([0317de3](https://github.com/t0/rfmux/commit/0317de34acc70798867c757c35a80675a4949e83))
* **periscope:** unified tabbed interface with dockable panels ([#44](https://github.com/t0/rfmux/issues/44)) ([7cb76c7](https://github.com/t0/rfmux/commit/7cb76c7b9a0b46f6aa4b617916ce313f710497bb))
* **release-please:** yml file for release please testing ([fa160c8](https://github.com/t0/rfmux/commit/fa160c88971833ec7879a9cba247daebbfb7c7eb))


### Bug Fixes

* **change-test-name:** change test name ([4f774cf](https://github.com/t0/rfmux/commit/4f774cfab8859a79e559467335eb883c39885b97))
* **pfb_psd_mag_bin-error:** fixed the error caused because of an if statement, also adjusted the position of hover labels ([#46](https://github.com/t0/rfmux/issues/46)) ([2073506](https://github.com/t0/rfmux/commit/207350688bbfd53b997c8db3664ce7e254667ec8))
* **py-get-samples-and-update-noise-plot:** when reference is absolute the value is already in volts, it was converting again, its removed now ([#37](https://github.com/t0/rfmux/issues/37)) ([e19bee3](https://github.com/t0/rfmux/commit/e19bee3734442845261138161eb8e43c16bf0130))
* **test-push:** test push ([ca0836b](https://github.com/t0/rfmux/commit/ca0836bde6ce54cbc69be0cf57c600e49e2b67d6))


### Documentation

* **In-the-documents-folder:** Added overall description of the repository ([#28](https://github.com/t0/rfmux/issues/28)) ([cc89540](https://github.com/t0/rfmux/commit/cc895404499763e7a899108beed215b5ddde547f))
