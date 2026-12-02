# Inkling-2-Mini Basalt V8 Optimization Stack (Blackwell `sm_120a` + Ryzen 7 7800X3D)

Branch `v8-inkling2-blackwell` layers four target-weight-preserving optimization tracks on top of upstream [`jesdga95/basalt`](https://github.com/jesdga95/basalt) (`cfe1bc2d`, `0.6.1+`), measured on **RTX 5070 12 GB (Windows 11 WDDM)** + **Ryzen 7 7800X3D (96 MiB L3, AVX-512)** at `128K --kv nvfp4`:

## Summary of Upstream PRs & V8 Stack

### Upstream PRs on `jesdga95/basalt`
- **#702 (MERGED):** `inkling2: add --kv nvfp4 (E2M1 + E4M3/16) KV cache mode` (hybrid full-attn NVFP4 + SWA FP8, `KLD 0.00673` on 100-chunk BF16 gate)
- **#825 (MERGED):** `inkling2: lossless DSpark VRAM reclamation (~316 MiB), w1 PCIe fix, and fused q8_1 Markov step`
- **#1013 (MERGED, salvaged `#826`):** `inkling2: stochastic DSpark drafting and two-stage dynamic head` (`DsDrawMeta` + `stage_tail_graph()`)
- **#822 (OPEN):** `core: fall back to NVML for free memory on Windows WDDM` (reviewer-confirmed `+290` / `+8.5%` GPU experts on WDDM)

### Four V8 Tracks (`cfe1bc2d` → `HEAD`)
1. **Track 1 — `0.6.1+` base + V7 ports + single-slot `<20 GiB` default + DSpark INT8 KV:**
   - Block-wise Walsh-Hadamard FHT on NVFP4 `head_` (`BASALT_HEAD_NVFP4=1`, `BASALT_HEAD_HADAMARD=1`, `hadamard_warp4<128>`) + runtime LM-head vocab trim (`BASALT_HEAD_TRIM`).
   - 7800X3D single-CCD 96 MiB L3 V-Cache expert warming + AVX-512 CPU prefetch (`--diag-l3-warm --diag-cpu-prefetch`).
   - Single-slot default (`o.batch = 0; o.batch_auto = false`) for spilled `<20 GiB` Inkling cards unless `--batch`/`--parallel` is specified, plus INT8 DSpark full-attention KV under `--kv nvfp4`.
2. **Track 2 — Progressive Prompt Loan Tranches:**
   - Raised `kLoanBytesPerWindow` (`192 → 384 MiB`), scheduled 4 deterministic progressive loan tranches (`+4/+8/+12/+16` rows past `r.pos`) with per-tranche `cudaEvent_t` completion checks, and set `BASALT_LOAN_WINDOW_READ=128` (`w128`).
3. **Track 3 — Compacted Stochastic `DFlash 2`:**
   - Implemented `hadamard_f32_rows` (`nvfp4_planes.{hpp,cu}`), `BASALT_HEAD_NVFP4+H128` & `BASALT_HEAD_TRIM` compatibility for `DFlash 2` (`−158.9 MiB` VRAM block-product compaction + `data/draft-vocab/inkling2-dflash2.txt` `32,768`-token draft vocab), and ported stochastic `draw_drafts` (`DsDrawMeta`, `q_ids_d_`, `q_p_d_`) into `Dflash2Hook`.
4. **Track 4 — Opt-In Tap Export Hooks + Two `0.6.1+` NVFP4 Disk KV Bug Fixes:**
   - Opt-in `BASALT_DUMP_TAPS` and `BASALT_DUMP_DF2_REF` hooks for local BF16 LoRA fine-tuning of the `DFlash 2` drafter (`177` rollout sequences / `111,236` tokens on a single RTX 5070 in `135.3s`, `2.88 GiB` peak VRAM, merged float64 → BF16 back into the `.basalt` pack).
   - Fixed `src/models/inkling2/session.cpp` (`visit_row_bytes(c.ring)` so FP8 sliding-window rings are not truncated to NVFP4 width) and `src/program/serve/session_engine.cpp` (`restore_image()` validates each checkpoint against `running_state(pos, false, rs).bytes()`).

## Measured Gains & Verification (V7 Baseline → V8 Track 4)

| Metric (`128K --kv nvfp4`) | V7 Baseline (DSpark) | V8 Track 4 (`auto` + Loan `w128` + Tuned Stochastic `DFlash 2`) | Delta / Check |
|---|---:|---:|---:|
| W1 Multi-Turn Agent Decode | `74.92 t/s` (`eff 58.60`, `16.54s`) | **`92.85 t/s`** (`eff 69.69`, `13.06s`) | **`+23.9%`** |
| W2 Live `temp=1.0` Decode | `89.49 wt` / `90.15 mean` / `87.85 med` | **`105.17 wt`** / `106.27 mean` / **`106.15 med`** (`dl=1.84`) | **`+17.5% wt` (`+20.8% med`)** |
| W3 Greedy Oracle (`--fixed-experts 1000 --reserve 640`) | `3/3` SHA-256 (`spec1=spec16`) | **`3/3` SHA-256 (`spec1=spec16` & vs Track 1)** | Exact (`track4_fixed1000.json`) |
| Unseeded TV Permutation (`300` trials × `2,000` shuffles) | — | **`0/5` `p <= 0.05`** (`p = 0.640..1.000`, `95.73%` acc) | No significant difference detected at 5 tested positions |
| Disk KV Save & Cross-Restart Restore (`9,316` tok) | — | **`9,315/9,315` reused** (`0.66s` / `0.80s` cold restart) | Exact recall PASS |

Full benchmark JSONs, LoRA fine-tuning scripts, and deep-dive reports are published in [`Sypher760-gif/local-llm-optimizations`](https://github.com/Sypher760-gif/local-llm-optimizations).
