# H3 LongForge 8.0.9

**Официальный репозиторий LongForge от AIBOB / Official LongForge repository by AIBOB.**

**EN | [Русский ниже](#русский)** · [Full RU/EN guide](README_8.0_RU_EN.md)

LongForge is a ComfyUI node pack for building multi-scene MiniMax H3 films in FL2VA and REF2VA.

**8.0.9 · 13 · HQ Finish**

- **For a scene**, enable **Scene HQ mode**. Use **Scene** for output size and refinement, and **Advanced** for precision, chunking and extra refine controls. For a single saved scene, choose **HQ SELECTED → Run**.
- **For the film**, leave **Scene HQ mode → OFF** and set **After export · H3 → regen2k** or **ic**. Choose a larger target in **Picture**. Use **Processing** for memory and sampling, **Output** for codec and frame rate, and **Models** for weights. Run **EXPORT FILM → Run** to keep the original plus an upscaled copy with the same audio.
- **Processing → Split long films** stays available with **Redraw strength = 0**. Keep it on for long films. If you turn it off, **Tile budget** limits the size of a single pass. A saved **windowed** transition remains accessible while redraw is enabled.
- **Bridge** keeps your selected draft when an insertion finishes between selecting a scene and typing the first character.
- **Both enabled** means both stages are on. Tabs only change which controls you see. Choose **OFF** on either row to disable that stage. Your settings are retained.

**Upscale the finished film**. **13 · HQ Finish** includes [H3 Video Upsampler 0.7.5 by sandpies](https://github.com/sandpies/ComfyUI-H3-Video-Upsampler). No external upsampler node is required. Get the weights listed in the guide. Leave **Scene HQ mode → OFF** and select **After export · H3 → regen2k**. For a 1 MP source try **2 MP**, **3D**, **Small faces → off**. Use **EXPORT FILM → Run** or **Export when done**. LongForge saves the original and an `.upscaled` copy with the same audio. This pass is off by default. Enable frame interpolation in only one stage (export RIFE/FILM or RTX Frame Generation, or Film RTX). LongForge checks each audio packet and its timing before publishing the second file.

**If NVENC is unavailable.** In **After export · H3**, LongForge opens the video encoder before requesting the first frame. If the NVENC session fails to open, video encoding switches to the CPU. Auto and H.264 use `libx264`, HEVC uses `libx265`, and AV1 uses `libsvtav1`. Upscaling stays on CUDA. Software encoding may take longer and requires the corresponding encoder in PyAV. Failures after encoding starts do not trigger a retry. The original export is preserved.

**8.0.8 · One soundtrack across scenes**

Choose **REF2VA** in **11 · Video & Continuity**. Add an audio file to **Reference Media** and select an **Audio use** mode.

- **Lock track (1:1)** — select **HARD**, turn off **Sound Release** and leave **09a Hourglass** bypassed. H3 receives fixed audio. **AUTO** exports saved source segments. Lip sync depends on the model.
- **Background mix (1:1)** — H3 generates its own audio. Music ducks under loud sounds and speech during export. Only scenes with a saved music segment get a background layer. A fixed portion bypasses ducking. Scene previews omit this layer.

Run **GENERATE NEXT**, then **EXPORT FILM** with **Audio master = AUTO**. For ordinary audio references keep **Reference clip** or **Follow scenes**.

**Network models in 8.0.8.** Prompt Assistant and Film Planner support local OLLAMA on port 11434 and SERVER on 8080/v1 by default. The ComfyUI operator can approve other endpoints with `LONGFORGE_LLM_OLLAMA_URLS` or `LONGFORGE_LLM_SERVER_URLS`. API keys also require `LONGFORGE_LLM_API_HOSTS`. Restart ComfyUI after changes. See Prompt Assistant in the RU/EN guide.

**8.0.7 · Reference audio and long queues.** Reference and Follow audio from phones, screen recorders and browsers no longer gets clicks: packet timestamps that jitter by a few milliseconds no longer cut the sound. The start offset and later gaps count together, and the sound follows the video clock again once the total exceeds 50 ms. During a render the editor reads the ComfyUI queue less often, which matters with several large workflows waiting. **Continue here** and **Geiru Drop** now also correct the scene number in films with a Bridge or Replace made before 8.0.6. If a scene was already shortened in an older version, run **PREVIEW SELECTED** or **EXPORT FILM** again: the new MP4 opens the right scene. If clicks were heard in earlier results, generate those scenes again; saved takes are not changed.

**8.0.6 · Project recovery and audio.** New exports and regenerated previews keep the correct scene selection after Bridge or Replace. For older projects, run **PREVIEW SELECTED** or **EXPORT FILM** again to refresh the metadata. **Check project** flags an incorrect scene count, film end or import offset. If the saved chain verifies, **Recover project** backs up head.json and corrects those fields without changing your takes or drafts. Export applies the ending audio fade once when removing import padding. Context Preview no longer cancels when an unconnected input appears after switching ImageScale.

**8.0.5 · Retake checks.** If an edit length differs from the number of saved frames, **Check project** reports the mismatch and **Clean unused** stops before deleting takes. Back up your project first. Restore the matching Retake files from a backup. If the last edit is damaged and you can discard it, use **RETAKE MOMENT → Undo last retake**. Run **Verify files** again and check the export.

**Project checks.** Restart ComfyUI and press **Ctrl+F5** after updating. Before a long queue, open **Check project** to read headers and look for missing dependencies. **Verify files** also reads saved takes and Retake files and compares available SHA-256 hashes. This can take time on long films. Neither check deletes files. Files without a previous checksum cannot be verified against their original contents. The size at 20 Mb/s is an example.

**Recovery.** After losing head.json, use **Recover project** and review the start of the film. New journal entries link to the saved Before chain. For older projects, check the selection in **Saved chains**. Save your workflow to keep drafts. Restore damaged Retake files from backup before **Clean unused**. **Continue here** keeps Trim In and limits Trim Out to the new end.

- [Main film workflow](workflows/H3_LongForge_FL2VA_REF2VA_v8.0.json)
- [RefMod Studio](workflows/RefMod_Studio_v8.0.json)

**09a · [H3 Hourglass](https://github.com/alisson-anjos/ComfyUI-H3-Hourglass)** is an optional H3 sampling accelerator by Alisson Anjos. It is bypassed by default. Install and update it separately. If ComfyUI reports a missing node, install it from the link or remove 09a and reconnect its MODEL input to the downstream MODEL socket. Use **GUIDE** or **LAST FRAME** for continuation. Bypass 09a for **PROTECTED**, **Geiru Drop**, **Bridge** and **Retake**.

**Manual install:** Place this repository's contents in `ComfyUI/custom_nodes/ComfyUI-H3-LongForge-NodePack/` (no nested copy). Install `requirements.txt` with ComfyUI's Python, restart ComfyUI, then open a workflow. If upgrading from a ZIP install, replace the old node pack rather than keeping two copies. Keep saved projects.

Use a ComfyUI build with native MiniMax H3 support and the V3 API. Select compatible model files in the workflow. The full film workflow references KJNodes, VEDA, and NVIDIA RTX VFX nodes, which are installed separately. Bypassing a node does not install its node type. See the full guide for dependencies, FFmpeg, and model setup.

Semantic Bridge defaults to Bypass. If testing a compatible adapter, try strength 0.10 first. Model and adapter weights are not included.

## Русский

**8.0.9 · 13 · HQ Finish**

- **Для сцены** включите **Scene HQ mode**. Во вкладке **Scene** задайте размер и параметры детализации. В **Advanced** находятся точность, обработка по частям и дополнительные настройки Refine. Для одной сохранённой сцены выберите **HQ SELECTED → Run**.
- **Для фильма** оставьте **Scene HQ mode → OFF** и выберите **After export · H3 → regen2k** или **ic**. Во вкладке **Picture** задайте размер больше исходного. **Processing** отвечает за обработку и память, **Output** за кодек и частоту кадров, **Models** за модели. Запустите **EXPORT FILM → Run**. Рядом с оригиналом появится увеличенная копия с той же звуковой дорожкой.
- **Bridge** сохраняет выбор черновика, даже если вставка закончилась между выбором сцены и первым введённым символом.
- **Both enabled** означает, что включены оба этапа. Вкладки только переключают видимые параметры. Чтобы отключить этап, выберите **OFF** в соответствующей строке. Значения сохраняются.

**Апскейл готового фильма**. В **13 · HQ Finish** встроен [H3 Video Upsampler 0.7.5 от sandpies](https://github.com/sandpies/ComfyUI-H3-Video-Upsampler). Отдельная установка ноды не нужна. Скачайте веса по таблице в руководстве. Оставьте **Scene HQ mode → OFF**, выберите **After export · H3 → regen2k**. Для исходника около 1 МП начните с **2 MP**, **3D**, **Small faces → off**. Запустите **EXPORT FILM → Run** или включите **Export when done**. LongForge сохранит оригинал и копию `.upscaled` с той же звуковой дорожкой. По умолчанию обработка выключена. Включайте интерполяцию только на одном этапе (RIFE/FILM или RTX Frame Generation при экспорте, либо Film RTX). Перед сохранением второй копии LongForge проверяет аудиопакеты и их тайминг.

**Если NVENC недоступен.** В режиме **After export · H3** LongForge открывает видеокодировщик до получения первого кадра. Если открыть сессию NVENC не удаётся, LongForge переключает кодирование на CPU. Для Auto и H.264 используется `libx264`, для HEVC — `libx265`, для AV1 — `libsvtav1`. Сам апскейл продолжает работать на CUDA. Программное кодирование может занять больше времени и требует соответствующего кодировщика в PyAV. При ошибке после начала кодирования автоматического повтора нет. Исходный экспорт сохраняется.

**8.0.8 · Своя дорожка на несколько сцен**

В **11 · Video & Continuity** выберите **REF2VA**. Добавьте аудиофайл в **Reference Media → Audio use** и выберите один режим.

- **Lock track (1:1)** — укажите **HARD**, выключите **Sound Release** и оставьте **09a Hourglass** в Bypass. H3 получает фиксированный звук. **AUTO** берёт для экспорта сохранённые фрагменты исходника. Синхронность губ зависит от модели.
- **Background mix (1:1)** — H3 создаёт собственный звук. При экспорте музыка приглушается под громкими звуками и речью. Музыка звучит только в сценах, где она сохранена. Часть сигнала остаётся без приглушения. В превью сцены фон не подмешивается.

Запустите **GENERATE NEXT**, затем **EXPORT FILM → Audio master = AUTO**. Для обычного звукового референса оставьте **Reference clip** или **Follow scenes**.

**Сетевые модели в 8.0.8.** В Prompt Assistant и Film Planner без настройки работают локальные OLLAMA на порту 11434 и SERVER на 8080/v1. Другие адреса разрешает владелец ComfyUI через `LONGFORGE_LLM_OLLAMA_URLS` или `LONGFORGE_LLM_SERVER_URLS`. Для API-ключа также требуется `LONGFORGE_LLM_API_HOSTS`. После настройки перезапустите ComfyUI. См. раздел Prompt Assistant в руководстве RU/EN.

**8.0.7 · Звук референсов и длинные очереди.** В звуке Reference и Follow из видео с телефона, записи экрана или браузера больше не появляются щелчки: дрожание меток времени на несколько миллисекунд больше не режет звук. Начальный сдвиг и последующие паузы считаются вместе: как только расхождение с видео превышает 50 мс, звук возвращается на своё место. Во время рендера редактор реже читает очередь ComfyUI, это заметно, когда ждут несколько больших workflow. **Continue here** и **Geiru Drop** теперь исправляют номер сцены и в фильмах, где Bridge или Replace сделан до 8.0.6. Если сцену уже укоротили в старой версии, повторите **PREVIEW SELECTED** или **EXPORT FILM**: новый MP4 откроет нужную сцену. Если в прошлых результатах слышны щелчки, сгенерируйте эти сцены заново; сохранённые дубли не меняются.

**8.0.6 · Восстановление и звук.** После Bridge и Replace в новых MP4 сохраняется правильный номер сцены. Для старого проекта повторите **PREVIEW SELECTED** или **EXPORT FILM**, чтобы обновить данные восстановления. **Check project** выявляет неверное число сцен, конец фильма и отступ импорта. Если цепочка цела, **Recover project** сохраняет копию head.json и исправляет эти поля, сохраняя дубли и черновики. При удалении отступа импорта звук в конце затухает один раз. Context Preview больше не отменяется из-за пустого входа при переключении ImageScale.

**8.0.5 · Проверка Retake.** Если длина правки не совпадает с числом сохранённых кадров, **Check project** покажет ошибку, а **Clean unused** остановится до удаления дублей. Сначала скопируйте проект. Восстановите соответствующие файлы Retake из резервной копии. Если испорчена последняя правка и она больше не нужна, выберите **RETAKE MOMENT → Undo last retake**. Затем повторите **Verify files** и проверьте экспорт.

**Проверка проекта.** После обновления перезапустите ComfyUI и нажмите **Ctrl+F5**. Перед большой очередью откройте **Check project**. Быстрая проверка читает заголовки и ищет пропавшие зависимости. **Verify files** дополнительно читает сохранённые дубли и правки Retake, сверяет доступные SHA-256. На длинных фильмах это занимает время. Проверка ничего не удаляет. Если нет старой контрольной суммы, подтвердить исходное содержимое файла нельзя. Размер экспорта при 20 Мбит/с дан для примера.

**Восстановление.** После потери head.json откройте **Recover project** и проверьте начало фильма. В новых записях журнала есть ссылка на сохранённую цепочку Before. Для старых проектов проверьте выбор в **Saved chains**. Сохраняйте workflow для черновиков. Если повреждён Retake, восстановите его файл из копии до **Clean unused**. **Continue here** сохраняет Trim In и ограничивает Trim Out новым концом.

LongForge — набор нод для многосценного видео в ComfyUI на MiniMax H3 (FL2VA / REF2VA).

- [Основной workflow для видео](workflows/H3_LongForge_FL2VA_REF2VA_v8.0.json)
- [RefMod Studio](workflows/RefMod_Studio_v8.0.json)
- [Полная инструкция RU/EN](README_8.0_RU_EN.md)

**09a · [H3 Hourglass](https://github.com/alisson-anjos/ComfyUI-H3-Hourglass)** — внешняя нода Alisson Anjos для ускорения генерации видео на H3. В шаблоне она выключена (Bypass). Устанавливается и обновляется отдельно. Если ComfyUI сообщает о недостающей ноде, установите её по ссылке или удалите 09a и соедините входящий и выходящий MODEL напрямую. Для продолжения выберите **GUIDE** или **LAST FRAME**. Отключите 09a для **PROTECTED**, **Geiru Drop**, **Bridge** и **Retake**.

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

Thanks to the author of LockAudio v5.2/v5.3 for the audio improvements. / Спасибо автору LockAudio v5.2/v5.3 за вклад в аудиофункции.
