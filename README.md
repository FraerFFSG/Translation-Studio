# Translation Studio

**English** · [Русский](README.ru.md) · [Changelog](CHANGELOG.md)

[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
[![Plugin for WanGP](https://img.shields.io/badge/plugin%20for-Wan2GP%20%28WanGP%29-orange.svg)](https://github.com/deepbeepmeep/WanGP)

A plugin for [Wan2GP (WanGP)](https://github.com/deepbeepmeep/WanGP) by **deepbeepmeep**. It dubs a video into Russian with the voices of the people in it. Music, noises and laughter stay as they were. Everything runs on your own video card.

> The interface is in Russian, and Russian is the only language it dubs into. The original can be in any language Whisper recognises.

![Main screen: source video, result, one button and a progress panel](docs/main.png)

*A made-up project; the times in the picture are not real.*

## What it does

- **One button** from a video to a dubbed film, or two steps with a chance to correct the translation in between.
- **Finds the speakers** by voice and gives each of them their own Russian voice, cloned from the video without the original accent.
- **Translates in context** with a local language model. It knows who is speaking, so grammatical gender is right.
- **Checks itself.** Speech recognition listens to every recorded line; an unclear one is recorded again.
- **Keeps the original sound.** Only the voices are removed, and the Russian lines are matched to the loudness of the film.
- **Lip sync** with MuseTalk, if you want it.
- **Only what changed is redone** when you edit a line, stop the work or come back a week later.
- **Plays everywhere:** MP4 with H.264 and AAC, tested with TVs and USB sticks in mind. Takes almost any input ffmpeg can read.

![Line table: speaker, original, translation and suggested variants](docs/lines.png)

## Requirements

- [Wan2GP / WanGP](https://github.com/deepbeepmeep/WanGP) 21 or newer, installed and working
- Windows and an NVIDIA card. Developed and tested on one computer with an RTX 3060 12 GB; Linux has not been tried.
- CUDA 12 libraries for speech recognition: the [CUDA Toolkit 12](https://developer.nvidia.com/cuda-toolkit-archive), or `pip install nvidia-cublas-cu12 nvidia-cuda-runtime-cu12` with WanGP's Python
- About 12 GB of disk space for models, 4 GB more for lip sync

## Installation

1. In WanGP open **Apps & PlugIn Manager**, paste `https://github.com/FraerFFSG/Translation-Studio` and install it.

   Or by hand, from the `Wan2GP/plugins` folder:

   ```
   git clone https://github.com/FraerFFSG/Translation-Studio
   python -m pip install -r Translation-Studio/requirements.txt
   ```

   Use the same Python that starts WanGP.
2. Enable the plugin and restart WanGP.
3. Download the translator in **Configuration → Deepy / Prompt Enhancer → Qwen3.5-4B Abliterated** (5 GB). Until you do, the plugin translates with NLLB, which is faster but more literal.

The other models are downloaded once, when they are first needed.

## How to use it

1. Load a video.
2. Press **«Сделать всё сразу»** (Do everything at once) and wait. The panel shows the current stage and when it will finish.

To correct the translation first, press **«1 · Распознать и перевести»** (Recognise and translate), edit the table, then press **«2 · Озвучить и собрать видео»** (Dub and assemble). The film appears in WanGP's `outputs`; everything else stays in `outputs/scene_studio/<project>`.

As a guide, a 47-second clip took 3 min 50 s on the RTX 3060, without lip sync.

The [Russian guide](README.ru.md) covers everything in detail.

## Optional translation check

With your own [DeepSeek](https://platform.deepseek.com) API key (a paid service), the plugin can ask DeepSeek to point out doubtful lines and suggest better ones.

This is off until you agree to it. Then the title, the lines, the character names and the translation are sent, never the video or the sound. The key is kept in Windows Credential Manager.

## Limits

- The number of speakers is an estimate. Similar voices may be merged; you can fix this in the table.
- Lines spoken at the same time are dubbed one after another in the voice you choose, not mixed again.
- Lip sync changes the lower half of the face. Profiles, covered mouths and fast movement may show artefacts.
- 4K video is reduced to Full HD.

## Tests

From WanGP's folder, with its Python:

```
python plugins/Translation-Studio/tests/run.py
```

No model or video card is needed. One file: `run.py test_sound`.

## Credits and licences

The plugin's own code is under the [MIT licence](LICENSE). What it works with has its own terms:

| Project | Used for | Licence |
|---|---|---|
| [Wan2GP / WanGP](https://github.com/deepbeepmeep/WanGP) by deepbeepmeep | The application this plugin runs in | WanGP Community License |
| [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) | Russian speech | Code Apache 2.0, **weights CC BY-NC** |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | Translation | Apache 2.0 |
| [NLLB-200](https://huggingface.co/facebook/nllb-200-distilled-600M) | Fallback translation | **CC BY-NC 4.0** |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | Speech recognition | MIT |
| [MuseTalk](https://github.com/TMElyralab/MuseTalk) | Lip sync; its code is downloaded on first use | MIT |
| BS-RoFormer, pyannote, 3D-Speaker | Voices, background and speakers, through WanGP | See WanGP |

**The OmniVoice and NLLB weights are for non-commercial use only.** Read their terms before you publish anything for money. Dub other people's voices and videos only where you have the right to.
