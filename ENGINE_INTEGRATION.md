# Offline Face Swap Engine Integration Plan

## Goal

Implement video face swapping inside this Android application. Media decoding, inference, compositing, and MP4 encoding must run locally on the device. The app must not upload selected media or require an account.

## Device target

The first target is Android ARM64 on MediaTek hardware. Qualcomm QNN is not assumed. The initial backend must be CPU-compatible; an optional Vulkan/GPU backend can be evaluated after a correct CPU result exists.

## Pipeline milestones

1. **Runtime foundation** — choose and pin an Android inference runtime; verify its AAR/native ABI and license.
2. **Model and license gate** — use only a face-swap model and supporting detector/landmark/embedding models whose individual licenses permit the intended personal use and redistribution/download flow. Keep model attribution and license notices in the app. Do not bundle weights until redistribution terms are confirmed.
3. **Single-image proof** — load one source photo and one target photo; detect faces, align the target crop, run the swap model, blend the result, and save a still image.
4. **Video pipeline** — decode video frames with Android MediaCodec, process frames sequentially with bounded memory, preserve audio, and encode an MP4.
5. **Device validation** — test on a MediaTek ARM64 device for model load, face detection, successful still swap, short-video swap, audio sync, cancellation, and memory use.

## Non-negotiable correctness rules

- The Start action must remain disabled until a compatible model set is installed and verified.
- Never display a completed state or offer an APK as functional until a real source/target test has produced a playable swapped MP4.
- Keep media on-device. Do not add network permissions for media processing. Model downloads, if required, must be explicit, integrity-checked, and separate from processing.
- Require the user to confirm they have permission to use the people’s likenesses. Preserve effective protections against non-consensual intimate imagery and sexual content involving minors.
- Do not silently fall back to a fake preview, unchanged video, or face detection without swapping.

## Licensing findings (checked 2026-12-04)

- FaceFusion framework code is distributed under OpenRAIL-AS; its license has use restrictions.
- FaceFusion model assets have individual licenses. The upstream license catalogue marks INSwapper as Non-Commercial, HyperSwap as ResearchRAIL, and some alternatives such as GHOST as Apache-2.0. Supporting face-analysis assets may have separate terms.
- ncnn is BSD-3-Clause, but using ncnn alone does not provide a face-swap model or pipeline.
- The Android FaceFusion Mobile repository inspected during development does not expose a clear license file at its repository root. Do not copy its app/native implementation unless its author grants permission or a clear applicable license is found.

Sources:
- https://docs.facefusion.io/introduction/licenses
- https://github.com/facefusion/facefusion/blob/master/LICENSE.md
- https://github.com/Tencent/ncnn

## Current status

Planning and license review only. No inference engine has been integrated yet. The existing app remains a media-picker foundation until the milestones above are implemented and tested.
