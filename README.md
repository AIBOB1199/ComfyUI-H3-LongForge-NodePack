# H3 LongForge 8.0

**Официальный репозиторий LongForge от AIBOB / Official LongForge repository by AIBOB.**

**EN | [Русский ниже](#русский)** · [Full RU/EN guide](README_8.0_RU_EN.md)

LongForge is a ComfyUI node pack for building multi-scene MiniMax H3 films in FL2VA and REF2VA.

- [Main film workflow](workflows/H3_LongForge_FL2VA_REF2VA_v8.0.json)
- [RefMod Studio](workflows/RefMod_Studio_v8.0.json)

**Manual install:** Place this repository's contents in `ComfyUI/custom_nodes/ComfyUI-H3-LongForge-NodePack/` (no nested copy). Install `requirements.txt` with ComfyUI's Python, restart ComfyUI, then open a workflow. If upgrading from a ZIP install, replace the old node pack rather than keeping two copies. Keep saved projects.

Use a ComfyUI build with native MiniMax H3 support and the V3 API. Select compatible model files in the workflow. The full film workflow references KJNodes, VEDA, and NVIDIA RTX VFX nodes, which are installed separately. Bypassing a node does not install its node type. See the full guide for dependencies, FFmpeg, and model setup.

Semantic Bridge defaults to Bypass. If testing a compatible adapter, try strength 0.10 first. Model and adapter weights are not included.

## Русский

LongForge — набор нод для многосценного видео в ComfyUI на MiniMax H3 (FL2VA / REF2VA).

- [Основной workflow для видео](workflows/H3_LongForge_FL2VA_REF2VA_v8.0.json)
- [RefMod Studio](workflows/RefMod_Studio_v8.0.json)
- [Полная инструкция RU/EN](README_8.0_RU_EN.md)

**Ручная установка:** положи содержимое репозитория в `ComfyUI/custom_nodes/ComfyUI-H3-LongForge-NodePack/` без дополнительной вложенной папки. Установи зависимости из `requirements.txt` через Python от ComfyUI и перезапусти ComfyUI. Если ставишь поверх старой версии, замени нодпак, а не держи две копии. Сохранённые проекты не трогай.

Нужен ComfyUI с нативной поддержкой MiniMax H3 и API V3. Для полного workflow отдельно ставятся KJNodes, VEDA и ноды NVIDIA RTX VFX. Bypass отключает ноду, но не устанавливает недостающий тип. Настройка моделей, зависимостей и FFmpeg описана в полной инструкции.

Semantic Bridge по умолчанию отключён (Bypass). Если хочешь проверить совместимый адаптер, начни с 0.10. Весов моделей и адаптеров в комплекте нет.

[Лицензия MIT](LICENSE) · [Сторонние компоненты и лицензии](THIRD_PARTY_NOTICES.md)

## Поддержать проект / Support LongForge

[Telegram: @aibobpublic](https://t.me/aibobpublic)

- **BNB Smart Chain:** `0xdCf9846A1B0F2fe32E19dC9CFdDC5194CC13D108`
- **TON:** `UQCeukjBulZw9gni1jv8NLRgtmgHDQ6mUiS2qf3716XobIxA`
- **TRON / TRC20:** `THLU3yu8VpoPqP4bMLCp86FRhoCweJ2Qz4`

Перед переводом проверь сеть. / Check the network before sending.
