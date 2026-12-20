# Что можно улучшить в `etch`

Документ отражает состояние ветки `master` после добавления двухфазных pipeline,
кэша эмбеддингов, tiled VAE decode, graceful shutdown и первых unit-тестов.

Правило выполнения: **один незавершённый пункт — одна отдельная ветка и один PR**.
Тесты, документация и обновление статуса пункта входят в ту же ветку. Новые
зависимости и изменения публичного CLI обсуждаются отдельно до реализации.

---

## 1. Корректность и воспроизводимость

## 2. Надёжность и управление ресурсами

## 3. Архитектура и рефакторинг

- [ ] **Не создавать большой общий abstraction layer для FLUX и SDXL**
  Общие helpers стоит выделять только там, где совпадают инварианты: валидация
  output/tiling, JSONL metadata, завершение прогресса при ошибках. Text encoding,
  scheduler, latents и model config оставить самостоятельными в каждом pipeline.

## 4. UX, CLI и диагностика

- [ ] **Добавить позицию в батче и итоговую сводку**
  Выводить `[current/total]` для каждого seed, а в конце — число успешных и
  неуспешных генераций, общее и среднее время. Прерванный батч отображать отдельно.

- [ ] **Закрыть оставшиеся silently ignored комбинации флагов**
  Предупреждать о `--quantization` с полным FLUX, `--lora-scale` без `--lora`,
  `--vae-tile-overlap` без tiling. По возможности использовать явность аргумента
  из clap вместо сравнения с default; не делать ложных warning для значения по
  умолчанию, если пользователь не передавал флаг.

- [ ] **Добавить `--prompt-file <path>` и/или `--prompt -` для stdin**
  Определить взаимоисключение с обычным `--prompt`, обработку UTF-8, пустого
  файла и ошибок чтения. Добавить CLI-тесты без загрузки модели.

- [ ] **Добавить обслуживание embedding cache**
  Команда/флаг для очистки `~/.cache/etch/embeddings/` и вывод размера/пути кэша.
  Операция удаления требует явного подтверждения пользователя и не должна
  запускаться вместе с генерацией неявно.

- [ ] **Определить политику перезаписи `--output`**
  Сейчас повторный запуск с явным output и тем же seed перезаписывает изображение.
  Либо документировать overwrite, либо добавить no-clobber по умолчанию и явный
  `--overwrite`; выбранный вариант покрыть CLI-тестами.

## 5. Производительность

- [ ] **T5: эксперимент с усечением padding**
  Сейчас T5 всегда обрабатывает 256 токенов. Усечение может ускорить короткие
  промпты, но candle-T5 не маскирует pad-токены, поэтому embeddings и изображения
  изменятся. Реализовывать только как отдельный экспериментальный режим с новой
  версией cache key и сравнением качества/времени; не включать по умолчанию.

- [ ] **Документировать `RAYON_NUM_THREADS` для GGUF**
  Добавить в README/Troubleshooting пример настройки числа CPU-потоков и пояснение,
  когда ограничение потоков снижает нагрузку и потребление памяти.

## 6. Тестирование и CI

- [ ] **Добавить unit-тесты преобразований LoRA**
  Частично сделано в PR #42 (планирование diffusers/ldm, alpha/rank scaling,
  zero-match, неполные пары). Осталось: `te_lora_base_to_weight_key`,
  `greedy_tokenize`, malformed input.

- [ ] **Добавить integration smoke-test запуска**
  `--cpu --n-steps 1` не удешевляет загрузку модели, поэтому полный model smoke
  запускать вручную или в scheduled CI с HF cache, а не на каждый PR. Быстрые
  CLI integration-тесты должны проверять validation и dispatch без скачивания весов.

## 7. Документация и мелкие улучшения

- [ ] **Дополнить doc-комментарии для API LoRA в `src/lora.rs`**
  После перехода на ленивый мерж публичный API: `merge_lora_weight`,
  `build_unet_lora_plan`, `LoraPlan`, `LazyLoraBackend`, `apply_te_lora`.
  Описать поддерживаемые форматы, счётчик применённых слоёв,
  поведение при unmatched keys и отсутствие runtime LoRA после мержа.

- [ ] **Добавить ссылки на источники констант scheduler'ов**
  Пояснить `BETA_START=0.00085`, `BETA_END=0.012`, `TRAIN_STEPS=1000`,
  `STEPS_OFFSET=1` и `RHO=7` ссылками на diffusers/Karras paper.

- [ ] **Согласовать размер SDXL по умолчанию**
  Код использует 768×1024, тогда как часть документации может намекать на
  1024×1024. Либо сменить default как отдельное поведенческое изменение, либо
  явно задокументировать причину текущего разрешения.

- [ ] **Добавить README для разработчиков**
  Описать `cargo fmt`, `cargo test`, `cargo clippy --features metal`, CPU-only CI,
  запуск model smoke-test и процесс добавления новой модели/pipeline.

---

## Уже реализовано

- [x] **P2: cooperative cancellation, Metal CI и гигиена** — PR #52.
  `signals::stage` проверяет interrupt до/после каждого синхронного fetch/load/
  tokenize/encode, `signals::run_steps` — перед каждым denoising-шагом и после
  последнего; VAE-тайлы проверяются перед каждым и после финального, оба pipeline
  дополнительно проверяют после VAE decode и прямо перед `save_image`. Отмена в
  `prepare` даёт exit 130 без failure-записи и изображения, отмена в generate идёт
  через `SeedOutcome::Interrupted` (progress bar очищается). Одиночный синхронный
  download/forward всё ещё не прерывается первым Ctrl-C; второй — immediate.
  В CI добавлен macOS job `metal-check` (`cargo check --features metal`). GGUF-загрузчик
  пишет через `tracing::info!` вместо print!/println!; `EmbeddingCache::default_dir()`
  возвращает `Option<PathBuf>` — без home warning и работа без кэша. Тесты: 103 unit +
  1 integration.
- [x] **P1-харденинг границ архитектуры** — PR #51.
  Pipeline стал typestate: `prepare` потребляет неподготовленный билдер и возвращает
  `Box<dyn PreparedPipeline>`, а `generate` принимает только `GenerateRequest { seed, output }`;
  dimensions/steps/tiling/guidance/scheduler/dtype и веса живут в prepared-состоянии.
  `main::process_seed` возвращает `Generated`/`Failed`/`Interrupted`: ошибки mkdir —
  фейл конкретного seed, ошибки записи лога — только warning, прерывание — exit 130
  без failure-записи; изображение пишется в короткий temp в той же директории и
  переименовывается после успешного кодирования. FLUX CLIP обрезается до 77 токенов
  с сохранением terminal EOS и паддингом EOS; `clip_encoding=v2` инвалидирует только
  FLUX-кэш. JSONL schema v2: `manifest` с эффективными значениями, canonical
  kebab-именами, `etch_version`, `noise_algorithm`, provenance весов с Hub snapshot
  ревизиями (или local path), LoRA/`lora_scale`/`clip_skip` для SDXL и корректным
  quantization только для Hub GGUF. Ключи embedding cache включают ревизии
  tokenizer/config/encoder для FLUX и default SDXL (локальные модели — content digests).
  Проверки: 98 unit + 1 integration, fmt, clippy default+metal, openspec strict.
- [x] **Контекст ошибок HuggingFace Hub** — PR #49.
  `hub::fetch` принимает `repo_id` явно и оборачивает ошибку Hub контекстом
  `failed to fetch '<file>' from '<repo>'`, сохраняя исходную ошибку в cause-цепочке.
  Загрузка весов идёт в фатальном `prepare()` до per-seed цикла, поэтому в `log.jsonl`
  failure-записи нет — сообщение видно в выводе процесса. Клиент строится через
  `hub::client()` (`ApiBuilder::from_env` + явный `HF_TOKEN`), так что `HF_ENDPOINT`
  и `HF_TOKEN` из подсказок действительно работают; это проверяет интеграционный тест
  `tests/hub_endpoint.rs` с локальным endpoint'ом. Для 401/403 добавляется подсказка
  про gated/private репозиторий и `HF_TOKEN`/`huggingface-cli login`, для
  `ureq::Error::Transport` — про сеть/прокси/`HF_ENDPOINT`; классификация рекурсивно
  проходит через `ApiError::TooManyRetries`. Чтобы матчить enum статуса, а не строки,
  `ureq` добавлен прямой зависимостью (он и так коммитится через sync-API `hf-hub`).
  Поведение зафиксировано новой capability-спекой `openspec/specs/hub-fetch/spec.md`.

- [x] **FLUX: кэшировать `img_ids` в `prepare`** — PR #46.
  `img_ids` и `txt_ids` зависят только от height/width и длины T5-sequences, не
  от seed — теперь строятся один раз в `prepare` через `State::new` на
  dummy-тензоре формы шума. Per-seed в `generate` остался только noise +
  patchify; заодно убраны per-seed копии эмбеддингов (`t5_emb.repeat(1)` /
  `clip_emb.repeat(1)` при batch=1 заменены прямым использованием тензоров).
  Регрессионный тест `patchify_matches_state_new` сторожит совпадение
  inline-patchify с candle `State::new` (60 тестов).

- [x] **SDXL: параллельная загрузка text encoder'ов** — PR #45.
  При cache-miss CLIP-1 (ViT-L/14) и CLIP-2 (ViT-bigG) грузятся и кодируют
  промпт в параллельных потоках (`std::thread::scope`), по образцу FLUX.
  `--sequential-te` теперь действует на оба pipeline: в SDXL энкодеры
  загружаются по очереди, ограничивая пиковую память. Предупреждение CLI
  «--sequential-te is FLUX-only» удалено, семантика флага обновлена.
  Startup и peak RAM не замерялись — подтверждённого ускорения не заявляем;
  эффект ожидается только при cache-miss, повторные прогоны с тем же
  промптом используют embedding cache и не меняются.

- [x] **Условный SDXL forward-streaming эксперимент** — отменён: после PR #44
  plain SDXL укладывается в 5,64 GB RSS, что достаточно; вложения в послойный
  forward с kill-критериями не требуются.

- [x] **`pread`-once для обычного SDXL UNet** — PR #44.
  `StreamingTensors` вынесен из `lora.rs` в общий модуль
  `src/safetensors_stream.rs`, добавлен `StreamingBackend` (SimpleBackend без
  LoRA); обычный путь UNet в `sdxl/run.rs` собирается через него вместо
  `VarBuilder::from_mmaped_safetensors`. LoRA-путь использует тот же loader
  через `LazyLoraBackend`. Поддержан `F8_E4M3` (регрессия против mmap).
  Замер (тёплый embedding cache, Araminta, 512×512, 1 шаг, 3 чередующиеся
  пары): **10,31 → 5,64 GB RSS (−45,3%)**, контроль с LoRA ≈ 6,38 GB как в
  PR #42. Тесты: парсер (5 regression) + backend против mmap (равенство
  значений, BF16/FP8 → F32, contains/missing/shape mismatch). Всего 59 тестов.

- [x] **Закрыт WIP `feature/ssd-streaming`** — PR #43.
  Последнее состояние сохранено по SHA `e0f8240` («wip: preserve SDXL
  streaming forward + UNet structure analysis»). Причины закрытия: ручной
  forward не воспроизводит Candle UNet; флаги не были подключены; dense UNet
  требует чтения 4,782 GiB на каждый forward (20 шагов SDXL ≈ 95,6 GiB I/O);
  на Metal простой `drop` недостаточен из-за buffer pool; для FLUX нужные
  Candle API приватны. Новые измерения: обычный mmap SDXL — 10,31 GB RSS;
  `pread` + LoRA после PR #42 — 6,38 GB RSS. Новая работа ведётся от master
  по дорожной карте (`pread`-once → замер → условный forward-streaming).

- [x] **Ленивый LoRA-мерж для SDXL UNet** — PR #42.
  Вместо материализации всего UNet в CPU `HashMap` и изменения копии (`apply_lora`
  удалён) UNet собирается через кастомный `SimpleBackend` (`LazyLoraBackend` в
  `src/lora.rs`): базовые веса стримятся из safetensors послойно позиционными
  чтениями (`pread`, без mmap — mmap держал бы все затронутые страницы в RSS
  на всё время сборки и съедял бы выигрыш), мёрженные вычисляются послойно
  (`W + scale * U @ D` на F32) и сразу уходят на device. Пиковая RAM при
  `--lora`: была полная CPU-копия UNet (~5+ GB), стала одна раскладка
  (M + L + максимальный вес). Математика общая для UNet и text-энкодеров
  (`merge_lora_weight`), набор мёрженных тензоров строится один раз
  (`build_unet_lora_plan`: diffusers (`lora_unet_`, `alpha` опционален) →
  ldm/ComfyUI fallback с той же семантикой и ранней ошибкой при нуле
  совпадений). Тесты: планирование обоих форматов/alpha/неполные пары/
  zero-match, точная математика мержа, равенство lazy vs eager, ошибки shape
  с именем тензора, валидация парсера (oversized header, reversed offsets,
  truncated tensor, size mismatch, чтение валидного файла). Всего 54 теста.
  Замер пикового RSS (`araminta` + LoRA `69_sdxl`, `--n-steps 1`, 3 прогона,
  чередуя бинарники): 11,17 → 6,38 GB (−42,9%).

- [x] **Конфигурация SDXL UNet из `unet/config.json`** — PR #41.
  Новый модуль `src/sdxl/config.rs` парсит diffusers-конфиг (`block_out_channels`,
  `down_block_types`, `attention_head_dim`, `transformer_layers_per_block` — и
  скалярная, и массивная формы — и остальные поля) в `UNet2DConditionModelConfig`.
  Оба пути загрузки UNet (с LoRA и без) используют его; отличается только
  VarBuilder: `StreamingBackend` (стриминг) без LoRA, `LazyLoraBackend`
  (стриминг + послойный мерж) с LoRA. Неподдерживаемые
  блоки (`AttnDownBlock2D`) и рассинхрон массивов дают понятную ошибку. Тесты на
  парсинг SDXL-base конфига, скалярные формы, ошибки.

- [x] **Ошибки чтения embedding cache не скрываются** — PR #39.
  `EmbeddingCache::get` различает тихий miss (`Ok(None)`, записи нет) и `Err` с
  причиной (файл не читается или в нём нет ожидаемых тензоров). Оба pipeline ловят
  `Err`, печатают warning с причиной и пересчитывают эмбеддинги, что заодно
  перезаписывает плохую запись. Тест: miss vs повреждённая vs неполная запись.

- [x] **Атомарная запись embedding cache** — PR #38.
  `EmbeddingCache::set` пишет в уникальный temp-файл в той же директории
  (pid + случайный суффикс, параллельные процессы не пересекаются) и делает
  atomic rename поверх конечного файла; при ошибке temp-файл удаляется. Крэш
  больше не оставляет усечённую запись. Тесты: round-trip set/get и
  восстановление поверх повреждённого файла.

- [x] **Дешёвые проверки параметров до загрузки весов** — PR #37.
  `cli::validate_args` (расширение `--output` только png/jpeg; для dev-моделей
  `flux_guidance` конечный и в 0.0–100.0) запускается рядом с `validate_n_steps`.
  `cli::validate_dimensions` (ненулевые кратные размеры) и `cli::validate_vae_tiling`
  (tile > overlap, tile вписывается в латент = пиксели/8) вызываются первым делом
  в `prepare` обоих pipeline, так что ошибки tiling больше не всплывают после
  денойзинга, а нулевой размер не проходит `is_multiple_of`. Тесты: расширения
  output, NaN/inf/диапазон guidance, нулевые и некратные размеры, tiling.

- [x] **Однозначные и полные ключи embedding cache** — PR #36.
  `CacheKey::from_parts` кодирует части с длинами и версией формата (`v2`), так что
  разные последовательности частей не могут дать один вход SHA-256. Ключ SDXL
  опирается на содержимое: SHA-256 файла LoRA (плюс scale) и дайджесты четырёх
  файлов локальной модели, влияющих на эмбеддинги (`tokenizer/tokenizer.json`,
  `tokenizer_2/tokenizer.json`, оба `text_encoder*/model.safetensors`; UNet/VAE не
  хэшируются). Замена любого из этих файлов по тому же пути инвалидирует кэш.
  Regression-тесты: разбиения частей, пустые части, стабильность ключа, смена
  содержимого LoRA (перезапись одного пути в уникальном temp-каталоге). Записи
  старого формата не переиспользуются (промах кэша при первом запуске, старые
  файлы можно удалить вручную).

- [x] **Seed для GGUF и ограничения CPU** — PR #35.
  У `Pipeline` появился `noise_device()`: `main.rs` сидит устройство, которое
  фактически создаёт шум (для FLUX GGUF — CPU, а не GPU). Проверено, что в
  candle 0.11 `Device::set_seed` для CPU завершается ошибкой (`cannot seed the
  CPU rng`), то есть CPU-запуски по сути невоспроизводимы. При шуме на CPU
  выводится одноразовое предупреждение; в README добавлена явная заметка о
  воспроизводимости.

- [x] **Нормализация tiled VAE decode** — PR #34.
  `tiled_decode` накапливает `weight_sum` и делит итог на него; рампы feather-масок
  переведены на `(x+1)/(overlap+1)`, чтобы соседние тайлы никогда не давали нулевую
  сумму весов на шве. Тест с константным latent и identity decoder фиксирует
  константность выхода во всех пикселях, включая края и углы.

- [x] **Безопасный append в `log.jsonl`** — PR #24.
  Строка целиком форматируется и пишется одним `write_all` в append-mode файл.

- [x] **Graceful shutdown по Ctrl+C** — PR #25.
  Первое нажатие останавливает на границе шага/seed с кодом 130, второе — сразу.

- [x] **Запрет одновременных `metal + cuda`** — PR #26.
  `compile_error!` в `src/device.rs` исключает неоднозначный выбор backend.

- [x] **Предупреждения об основных флагах не своей модели**
  Реализованы `ignored_flag_warnings` и unit-тесты в `src/cli.rs`.

- [x] **Валидация `--n-steps`**
  Значение 0 отклоняется до загрузки модели; добавлена верхняя граница 1000.

- [x] **Лимит `--seed-range`**
  Диапазон ограничен 100000 seed'ами; overflow и oversized input покрыты тестами.

- [x] **Быстрое PNG-кодирование**
  `PngEncoder` использует `CompressionType::Fast` и `FilterType::Adaptive`.

- [x] **Unit-тесты Karras scheduler'ов**
  Проверяются границы, монотонность sigmas, диапазон timesteps и `n_steps=1`.

- [x] **Базовые unit-тесты CLI и сохранения изображений**
  На момент обновления документа `cargo test` выполняет 18 тестов успешно.

## Основные изменения предыдущего цикла

- PR #21 — candle 0.10.2 → 0.11.0.
- PR #22 — `prepare`/`generate`, reuse весов в батче, BF16→F32 перед FLUX VAE.
- PR #23 — dtype и CFG layout добавлены в ключ embedding cache.
- PR #27 — кэш feather-масок в tiled VAE decode.
