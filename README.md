## Multimodal Context-Aware Automatic Translation and Dubbing Pipeline for K-Content

Language direction is chosen at run time (default: English -> Korean):

```bash
python run_srt.py --content contents/parasite.json --video movie.mkv --subtitle movie.ko.srt \
    --source-lang ko --target-lang en
python run.py --video-root DIR --season 1 --episode 1 --source-lang en --target-lang ja
```

- Supported: en, ko, ja, zh, es, fr, de, ru, pt, it (see `languages.py`; add a language by adding one `Lang(...)`).
- Also settable with `DUB_SOURCE_LANG` / `DUB_TARGET_LANG`.
- Per-language settings live in `languages.py`: Whisper/TTS language, speech rate (units/sec, used to estimate dub length),
  length unit for the Length Agent, subtitle suffixes, subtitle font.
- Japanese/Chinese subtitle burn-in needs a CJK font (Noto Sans CJK) installed or placed in `fonts/`.
- Internal record keys such as `text_en` / `text_ko` are legacy names: they mean source text / target text.

### License

This work is licensed under the [Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
You are free to share and adapt the material for any purpose, including commercially, as long as you give appropriate credit,
provide a link to the license, and indicate if changes were made.

Third-party models used by this pipeline (EXAONE, Qwen3-Omni, Qwen3-TTS, Whisper, Demucs, WeSpeaker, etc.) are distributed under
their own licenses; please check each model's terms before use.

### Acknowledgements

This research was supported by the "Advanced GPU Utilization Support Program" funded by the Government of the Republic of Korea.
