# Third-party notices

LongForge's optional 3D latent-upscaler implementation in `hq.py` is adapted
from **Comfyui_Minimax_h3_latent_Upscaler** by LBH-123-AI.

Source: https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler

MIT License

Copyright (c) 2026 LBH-123-AI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

The optional model weights are not bundled with LongForge. The compatible third-party
checkpoint repository declares Apache-2.0:
https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler

---

LongForge's optional MiniMax H3 cache in `cache.py` was originally developed
after studying the dual-stream full-output cache design in **comfyui-AGSoft**
by AGSoft. LongForge Adaptive Native Cache uses its own branch-scoped lifecycle,
native-only guards, local/anchor risk model, independent video/audio gates,
bounded two-phase sketches, spike cooldown, compiler isolation and reporting.
Its optional scene-local AUTO controller adds calibration, periodic fresh-output
verification and automatic safety backoff; the manual profiles remain unchanged.

Source: https://github.com/Art-xmaster/comfyui-AGSoft

MIT License

Copyright (c) 2025 AGSoft

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

---

The integrated `refmod_runtime/` and `web/refmod_native_*` modules are adapted
from **ComfyUI-MiniMaxH3Mod** by Luisacaotica (Luisa), upstream manifest
0.2.7. LongForge includes all 16 functional nodes and namespaces their IDs,
web routes and model hooks. Its
own Studio, Library, scene controls, validation and transactional saving
share this runtime. No separate RefMod installation is required. Reference
files, example media and model weights are not bundled.

Source: https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod


MIT License

Copyright (c) 2026 Luisa (luisacaotica)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.


Feature organization was also informed by ComfyUI-DaSiWa-Nodes by
darksidewalker (https://github.com/darksidewalker/ComfyUI-DaSiWa-Nodes).
The LongForge guide,
import, export, tiled refinement and assistant modules are independently
authored; DaSiWa source code is not bundled or incorporated.

## LAST FRAME continuation (LongForge 6.1)

The single-image continuation workflow was informed by AGSoft LastFrameExtractor and the AGSoft author’s explanation. LongForge implements automatic extraction, native H3 conditioning and independent latent audio context internally. Existing AGSoft attribution and license notices remain applicable.

## External workflow dependencies in LongForge 7.0

The workflow connects Veda Sparse Attention from Veda-on-ComfyUI
(https://github.com/veda-sparse/Veda-on-ComfyUI) and Model Preview Override
from ComfyUI-KJNodes (https://github.com/kijai/ComfyUI-KJNodes).
Their source and model weights are not bundled or incorporated into this pack.
Install those projects separately and follow their own license notices.
VEDA's code is MIT; its SageAttention-derived arithmetic has BSD-3-Clause
notices and its predictor inherits the MiniMax H3 Community License, as
documented in VEDA's NOTICE.md. Existing LongForge and RefMod notices remain
unchanged.


## LongForge BLOCK cache (7.1)

`runtime/block_cache_core.py` and portions of `runtime/block_cache.py` are
adapted from **comfyui-minimax-h3-blockcache-T8** by T8mars, commit
`36336dcee1ecb49a5ee98426456aeb353c8535bd`.

Source: https://github.com/T8mars/comfyui-minimax-h3-blockcache-T8

Licensed under the Apache License, Version 2.0. The full license is included
at `licenses/T8_BLOCK_CACHE_APACHE_2.0.txt`. The original repository at that
commit does not contain a separate NOTICE file. Existing upstream notices
are retained. LongForge's changes are marked in the adapted source files:
private namespace, finite-score veto, memory accounting, execution-local
lifecycle, preflight dispatch, profiles and explicit experimental VEDA policy.
No separate T8 node pack or installation is required.

---

LongForge's optional Semantic Bridge node in `semantic_bridge.py` is an
independent MIT implementation that reads the public Semantic Bridge adapter
format (a 5120 → H → H → 5120 SiLU MLP stored as `fc1/fc2/fc3` tensors in
`.safetensors`) and applies the published blend: RMS-normalized input,
per-token RMS matching, `x + strength · (projected − x)`. No code from the
following projects is included:

- MiniMax H3 Semantic Bridge by speach1sdef178:
  https://github.com/Speach1sdef178/MiniMax-H3-Semantic-Bridge
- BUNNY H3 Conditioning Bridge by FourBunny (aa335615543-ux):
  https://github.com/aa335615543-ux/BUNNY_H3_Conditioning_Bridge
- Semantic Bridge nodes in comfyui-minimax-h3-audio-T8 by T8mars:
  https://github.com/T8mars/comfyui-minimax-h3-audio-T8

Adapter weights are not bundled. They are derived from MiniMax H3
representations and are distributed by their authors under their own terms;
the original Semantic Bridge project refers to the MiniMax H3 Community License
Agreement. Review those terms before using or redistributing an adapter.

## Embedded H3 Video Upsampler 0.7.5

Copyright (c) 2026 Sandpies. MIT. See [license](sandpies_h3/LICENSE), [credits](sandpies_h3/THIRD_PARTY_NOTICES.md) and [source and local changes](sandpies_h3/UPSTREAM.md). This includes the upstream IC task embedding. Standalone node registrations are excluded.

Thanks to the contributor of the LockAudio v5.2/v5.3 patches for the audio improvements.
