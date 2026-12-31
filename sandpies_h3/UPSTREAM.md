# Sandpies H3 Video Upsampler 0.7.5

Copyright (c) 2026 Sandpies. MIT. See LICENSE and THIRD_PARTY_NOTICES.md in this directory.

[Source snapshot](https://github.com/sandpies/ComfyUI-H3-Video-Upsampler/tree/7129bf55a7c66255e278a857b2eeaa992ffc5631). The standalone repository is generated from ComfyUI-Hand-Tie-Clips. This private copy is loaded on demand by LongForge. It does not register external node IDs or import another installation. The IC task tensor is included at its original Git LFS SHA-256 ed22192a3e152bda173303e3ab0ea6514578018ccb80bb4ab42f5406d038e65e.

LongForge changes include local-only YuNet lookup, a private cache keyed on video packets, separate VRAM planning data, current PyAV codec context properties, and a video-only staging file. LongForge adds the original sound and metadata after the picture pass. The free-form path loader and public node registration are excluded. Use LongForge Import Video for project input. The other image and video helpers are internal. No H3 model, LoRA, VAE, upscaler weight or face detector is bundled.

LongForge 8.0.8 also opens the video codec before consuming lazy input frames. An NVENC session that cannot open falls back to the corresponding CPU codec. Preserve this local change when updating save_video.py. Frame generation and upscaling keep their existing device selection.
