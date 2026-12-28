# H3 LongForge 8.0.7

**Официальный репозиторий LongForge от AIBOB / Official LongForge repository by AIBOB.**

**EN | [Русский ниже](#русский)** · [Full RU/EN guide](README_8.0_RU_EN.md)

LongForge is a ComfyUI node pack for building multi-scene MiniMax H3 films in FL2VA and REF2VA.

**8.0.7 · Reference audio and long queues.** Reference and Follow audio from phones, screen recorders and browsers no longer gets clicks: packet timestamps that jitter by a few milliseconds no longer cut the sound. The start offset and later gaps count together, and the sound follows the video clock again once the total exceeds 50 ms. During a render the editor reads the ComfyUI queue less often, which matters with several large workflows waiting. **Continue here** and **Geiru Drop** now also correct the scene number in films with a Bridge or Replace made before 8.0.6. If a scene was already shortened in an older version, run **PREVIEW SELECTED** or **EXPORT FILM** again: the new MP4 opens the right scene. If clicks were heard in earlier results, generate those scenes again; saved takes are not changed.

**8.0.6 · Project recovery and audio.** New exports and regenerated previews keep the correct scene selection after Bridge or Replace. For older projects, run **PREVIEW SELECTED** or **EXPORT FILM** again to refresh the metadata. **Check project** flags an incorrect scene count, film end or import offset. If the saved chain verifies, **Recover project** backs up head.json and corrects those fields without changing your takes or drafts. Export applies the ending audio fade once when removing import padding. Context Preview no longer cancels when an unconnected input appears after switching ImageScale.

**8.0.5 · Retake checks.** If an edit length differs from the number of saved frames, **Check project** reports the mismatch and **Clean unused** stops before deleting takes. Back up your project first. Restore the matching Retake files from a backup. If the last edit is damaged and you can discard it, use **RETAKE MOMENT → Undo last retake**. Run **Verify files** again and check the export.

**Project checks.** Restart ComfyUI and press **Ctrl+F5** after updating. Before a long queue, open **Check project** to read headers and look for missing dependencies. **Verify files** also reads saved takes and Retake files and compares available SHA-256 hashes. This can take time on long films. Neither check deletes files. Files without a previous checksum cannot be verified against their original contents. The size at 20 Mb/s is an example.

**Recovery.** After losing head.json, use **Recover project** and review the start of the film. New journal entries link to the saved Before chain. For older projects, check the selection in **Saved chains**. Save your workflow to keep drafts. Restore damaged Retake files from backup before **Clean unused**. **Continue here** keeps Trim In and limits Trim Out to the new end.

- [Main film workflow](workflows/H3_LongForge_FL2VA_REF2VA_v8.0.json)
- [RefMod Studio](workflows/RefMod_Studio_v8.0.json)

**09a · [H3 Hourglass](https://github.com/alisson-anjos/ComfyUI-H3-Hourglass)** is an optional H3 sampling accelerator by Alisson Anjos. It is bypassed by default. Install and update it separately. If ComfyUI reports a missing node, install it from the link or use the original workflow from the [8.0.7 release](https://github.com/AIBOB1199/ComfyUI-H3-LongForge-NodePack/releases/tag/v8.0.7). Use **GUIDE** or **LAST FRAME** for continuation. Bypass 09a for **PROTECTED**, **Geiru Drop**, **Bridge** and **Retake**.

**Manual install:** Place this repository's contents in `ComfyUI/custom_nodes/ComfyUI-H3-LongForge-NodePack/` (no nested copy). Install `requirements.txt` with ComfyUI's Python, restart ComfyUI, then open a workflow. If upgrading from a ZIP install, replace the old node pack rather than keeping two copies. Keep saved projects.

Use a ComfyUI build with native MiniMax H3 support and the V3 API. Select compatible model files in the workflow. The full film workflow references KJNodes, VEDA, and NVIDIA RTX VFX nodes, which are installed separately. Bypassing a node does not install its node type. See the full guide for dependencies, FFmpeg, and model setup.

Semantic Bridge defaults to Bypass. If testing a compatible adapter, try strength 0.10 first. Model and adapter weights are not included.

## Русский

**8.0.7 · Звук референсов и длинные очереди.** В звуке Reference и Follow из видео с телефона, записи экрана или браузера больше не появляются щелчки: дрожание меток времени на несколько миллисекунд больше не режет звук. Начальный сдвиг и последующие паузы считаются вместе: как только расхождение с видео превышает 50 мс, звук возвращается на своё место. Во время рендера редактор реже читает очередь ComfyUI, это заметно, когда ждут несколько больших workflow. **Continue here** и **Geiru Drop** теперь исправляют номер сцены и в фильмах, где Bridge или Replace сделан до 8.0.6. Если сцену уже укоротили в старой версии, повторите **PREVIEW SELECTED** или **EXPORT FILM**: новый MP4 откроет нужную сцену. Если в прошлых результатах слышны щелчки, сгенерируйте эти сцены заново; сохранённые дубли не меняются.

**8.0.6 · Восстановление и звук.** После Bridge и Replace в новых MP4 сохраняется правильный номер сцены. Для старого проекта повторите **PREVIEW SELECTED** или **EXPORT FILM**, чтобы обновить данные восстановления. **Check project** выявляет неверное число сцен, конец фильма и отступ импорта. Если цепочка цела, **Recover project** сохраняет копию head.json и исправляет эти поля, сохраняя дубли и черновики. При удалении отступа импорта звук в конце затухает один раз. Context Preview больше не отменяется из-за пустого входа при переключении ImageScale.

**8.0.5 · Проверка Retake.** Если длина правки не совпадает с числом сохранённых кадров, **Check project** покажет ошибку, а **Clean unused** остановится до удаления дублей. Сначала скопируйте проект. Восстановите соответствующие файлы Retake из резервной копии. Если испорчена последняя правка и она больше не нужна, выберите **RETAKE MOMENT → Undo last retake**. Затем повторите **Verify files** и проверьте экспорт.

**Проверка проекта.** После обновления перезапустите ComfyUI и нажмите **Ctrl+F5**. Перед большой очередью откройте **Check project**. Быстрая проверка читает заголовки и ищет пропавшие зависимости. **Verify files** дополнительно читает сохранённые дубли и правки Retake, сверяет доступные SHA-256. На длинных фильмах это занимает время. Проверка ничего не удаляет. Если нет старой контрольной суммы, подтвердить исходное содержимое файла нельзя. Размер экспорта при 20 Мбит/с дан для примера.

**Восстановление.** После потери head.json откройте **Recover project** и проверьте начало фильма. В новых записях журнала есть ссылка на сохранённую цепочку Before. Для старых проектов проверьте выбор в **Saved chains**. Сохраняйте workflow для черновиков. Если повреждён Retake, восстановите его файл из копии до **Clean unused**. **Continue here** сохраняет Trim In и ограничивает Trim Out новым концом.

LongForge — набор нод для многосценного видео в ComfyUI на MiniMax H3 (FL2VA / REF2VA).

- [Основной workflow для видео](workflows/H3_LongForge_FL2VA_REF2VA_v8.0.json)
- [RefMod Studio](workflows/RefMod_Studio_v8.0.json)
- [Полная инструкция RU/EN](README_8.0_RU_EN.md)

**09a · [H3 Hourglass](https://github.com/alisson-anjos/ComfyUI-H3-Hourglass)** — внешняя нода Alisson Anjos для ускорения генерации видео на H3. В шаблоне она выключена (Bypass). Устанавливается и обновляется отдельно. Если ComfyUI сообщает о недостающей ноде, установите её по ссылке или используйте исходный workflow 8.0.7 из [релиза](https://github.com/AIBOB1199/ComfyUI-H3-LongForge-NodePack/releases/tag/v8.0.7). Для продолжения выберите **GUIDE** или **LAST FRAME**. Отключите 09a для **PROTECTED**, **Geiru Drop**, **Bridge** и **Retake**.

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
