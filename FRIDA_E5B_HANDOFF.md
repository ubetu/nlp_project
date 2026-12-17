# FRIDA E5a/E5b — handoff продолжения (2026-12-18)

Это статусный handoff поверх `FRIDA_E5_HANDOFF.md` (там — первоначальное ТЗ E5a/E5b).
Задача прежняя: **только E5a и E5b**. Коммиты и push НЕ делать. Вычисления — в Colab; Mac — правка исходников и CLI.

## Последняя точка остановки

Короткий пилот на двух фолдах завершён. [Метрики и ограничения](FRIDA.md#e5b--пилот-lora-на-двух-фолдах-train). Сессия оставлена открытой. На момент паузы активных задач обучения нет. Прежде чем запускать что-либо, проверь `colab sessions`, `status.json`, существование чекпойнта и логи. Не запускай второй процесс, если предыдущий ещё пишет чекпойнт.

- fold0 завершён полностью. Fold1 сохранил `epoch1.npy`, затем выполнил первый шаг эпохи 2 и остановился на `steps_done=1108, epoch=2, next_batch=1`. Так исходный цикл успевает записать прогнозы до паузы. У AdamW 1 107 обновлений. Fold2, select, refit и validation E5b не запускались.
- Проверенный архив в RUN_DIR — `e5-r8-seed42-v1-pilot-fold1-ep1.tar.gz` и рядом `.sha256`. В нём оба `last.pt`, прогнозы, статусы и `resume/` с кодом CV и токенизированными входами. При потере VM восстанови исходное окружение, загрузи исходные данные, разверни архив в `runs/e5` по исходному handoff. Скопируй `resume/encoded-*.npz` в `runs/e5-cache/` и оба скрипта из `resume/` в `baselines/rusentne/` на новой VM. Для этого CV не нужен повторный extract. Архив содержит данные, не публикуй его.
- Для короткого продолжения до второй эпохи на fold1 в каталоге `/content/nlp_project` на VM выполни команды ниже. Сохрани `--epochs 3` для совместимости с исходной конфигурацией. От текущих 1 108 шагов ещё 1 107 шагов доведут до 2 215, включая один шаг третьей эпохи. При другой точке старта пересчитай лимит. При обрыве CLI проверь состояние процесса, затем повторно прочитай чекпойнт.

```bash
python -u baselines/rusentne/frida_e5.py --run-id e5-r8-seed42-v1 cv --variant e5b --fold 1 --epochs 3 --max-steps-this-call 1107 --resume
python baselines/rusentne/frida_e5_pilot.py --run-id e5-r8-seed42-v1 --folds 0 1 --epoch 2
```

Для проверки переносимости весов отдельно объедини по порядку fold0, fold1 предсказания одной эпохи и соответствующие метки train. На объединённых строках каждой модели вызови `frida_e2_search.grid_search` с `np.geomspace(0.125,8,401)`. Это верхняя оценка на данных подбора. Не используй эти веса для validation. В тесте первой эпохи выигрыш E5b при таком подборе всего 0,16 п. п. При отдельной настройке по фолдам он составлял 1,98 п. п.

## Окружение

- Colab CLI: `uvx --from google-colab-cli==0.8.1 colab` (алиас `frida_colab` в старом handoff).
- Сессия: `rusentne-frida-e5` (T4, torch 2.14.1+cu130, bf16 native False, Python 3.13). **Сессия живая** — не останавливать, пока не закончите E5b. Если VM протухла: `colab start -s rusentne-frida-e5` (диск `/content` может быть пуст — тогда повторить upload и extract).
- RUN_DIR (Mac): `/Users/kost/Downloads/frida-e5.aH08gL` — там `input.tar.gz` с датасетами; на VM распакован в `/content/nlp_project`, хэши совпадали.
- На VM в `/content/nlp_project` установлен исходный скрипт CV. На Mac и в `/content/e5-pilot-check` есть исправления для refit и обработки OOM. Не заменяй код текущего CV посреди фолда. Для refit используй исправленный скрипт из репозитория.
- RUN id: `e5-r8-seed42-v1`. Статусы: `runs/e5/<run>/status.json`; кеш: `runs/e5-cache/`.
- `colab exec`: kernel персистентен; таймаут exec клампится 3600 с и считается как **тишина kernel-а**: `subprocess(capture_output=True)` молчит до конца → CLI отваливается по TimeoutError, хотя kernel на VM докручивает код до конца (проверяйте по `status.json`, а не по выводу CLI). Для длинных циклов лучше отдельные exec-вызовы на чанк либо писать прогресс в файл и опрашивать его.
- Разрешение на передачу RuSentNE в свою Colab-сессию дано через исходный handoff; повторно не спрашивать.

## Что готово

| Этап | Результат |
|---|---|
| prepare | folds.tsv: 3716 групп, размеры 2214/2211/2212, StratifiedGroupKFold(3, shuffle, 42) |
| smoke e5a / e5b | ok (pipeline agreement, grad-assert через реальный `lora_step`) |
| extract train | features (6637, 3, 2048) fp32; prefix-cache check Δp=0.0005, flips=0 |
| extract validation | features (2845, 3, 2048); Δp=0.0007, flips=0 |
| cv e5a fold 0-2 | 10 эпох × 3 LR, head-only по кеш-фичам (~11 с/фолд) |
| select e5a | выбрано **(epoch 9, lr 0.001)**, OOF F1-PN = 0.5318; E5d-веса в `select/e5a/e5d/weights.json` |
| refit e5a | `refit/e5a/{head.safetensors, validation.tsv, ...}` |
| evaluate e5a | `e5a/metrics.json`; парный бутстрэп против E3b dynamic: mean +0.094, CI95 [0.063, 0.125], ноль не входит |
| cv e5b fold 0 | done, 3318 шагов, ~50 мин wall-clock (чанки по 300 + resume); `e5b/fold0/{epoch1..3.npy, last.pt, config.json}` |
| cv e5b fold 1 | paused, 1 108 шагов, прогнозы первой эпохи, 21 мин 13 с до записи прогнозов |

## Полный прогон, если решим продолжить после пилота

1. **cv e5b fold 1 и fold 2** — тот же цикл чанками, что и для fold 0:
   ```python
   # colab exec, timeout 3500
   for attempt in range(30):
       s = subprocess.run([sys.executable, "baselines/rusentne/frida_e5.py", "--run-id", "e5-r8-seed42-v1",
                           "cv", "--variant", "e5b", "--fold", "1", "--epochs", "3",
                           "--max-steps-this-call", "300", "--resume"],
                          cwd="/content/nlp_project", capture_output=True, text=True)
       if "already done" in s.stdout: break
       if s.returncode: raise SystemExit(s.stderr[-500:])
   ```
   На fold1 время обучения около 0,9 с/шаг без оценки, 1 107 батчей/эпоха. В fold0 было 3 318 батчей и 3 315 обновлений оптимизатора. Число пропусков проверяй по состоянию AdamW.
2. **select e5b → refit e5b → evaluate e5b**. Перед select проверь файлы всех трёх фолдов. Явно укажи `select --variant e5b --epochs-max 3` для полного прогона или `--epochs-max 1` при сравнении только первой эпохи всех трёх фолдов. Значение по умолчанию 10 выходит за пределы данных. Перед refit замени скрипт на версию из репозитория. Старая версия оценивала вторую модель без обученных адаптеров и могла записать готовый результат после паузы. В исправленной версии стадии `refit-e5b-train` и `refit-e5b` разделены. Если процесс остановлен между ними, повтори `refit --variant e5b --resume`. Полный train требует 1 660 шагов на эпоху плюс время на оценку.
3. **report** — печатает сводку по обоим вариантам.
4. **Backup**: `tar` `runs/e5/e5-r8-seed42-v1` (без `runs/e5-cache/`) в RUN_DIR; скачать локально в `baselines/rusentne/frida_e5a/` и `frida_e5b/` (validation.tsv, metrics.json, config, selection, weights).
5. Обновить `FRIDA.md` / `README.md` репозитория: F1-PN и Macro F1 до/после E5d для обоих вариантов, CI бутстрэпа, число unseen строк, время, GPU.
6. В самом конце: `colab stop -s rusentne-frida-e5`.

## Фиксы, уже внесённые в `frida_e5.py` (не повторять)

- `atomic_write`: tmp = `<stem>.tmp<suffix>` — иначе `np.save`/`np.savez` дописывают `.npy`/`.npz` и `os.replace` падает.
- `head-init.npy` → **`head-init.npz`** (`np.savez` требует `.npz`).
- extract/eval: `probs_from_features` вызывается под `torch.inference_mode()` (inference-тензоры нельзя в autograd).
- refit: `validation.tsv` строится из `load_split("validation")`, а не train (длина 2845, не 6637).
- evaluate: бутстрэп считает `metrics(y, labels)`, а не `f1_pn` (предсказания уже 1-D метки).
- `load_encodings`: `n = (len(starts)-1)//3`; отдаёт `.tolist()` (tokenizer и `pad_sequence` не принимают numpy-срезы).
- `lora_step`/`extract_features`: `pad_sequence([torch.as_tensor(s, dtype=torch.long) ...])`.
- `finish_step`: на skip-пути вызывается `scaler.update()` (иначе `unscale_() has already been called`).
- **GradScaler `init_scale=128, growth_interval=1e7`**. При нечисловых градиентах `scaler.update()` уменьшает scale. На конец fold0 он равен 16.
- `load_lora_checkpoint`: `copy_`/`load_state_dict` под `torch.no_grad()` (leaf-requires-grad).
- CLI `cv` требует `--epochs`.

## Ключевые факты (из исходного handoff)

- MODEL `ai-forever/FRIDA-Decisions-V2-1.8B` @ 30dc5a7f…; `pipeline("decision", fp16, device=0)`; head `Linear(2048,1)` fp32; `head-init.npz` в кеше.
- E5a: LRs 1e-4/3e-4/1e-3, batch 128, AdamW wd0, ≤10 эпох; select → (epoch, lr) по F1-PN, tie → меньший epoch, меньший LR.
- E5b: q_proj+v_proj первых 4 full-attn слоёв (3/7/11/15) = 8 LoRA, r8 α16 scale2, LR 1e-4, batch 4 упоминания, ≤3 эпохи, clip 1.0, GradScaler. Seed 42 управляет разбиением и порядком батчей, но инициализация A в пилоте CV не была зафиксирована. Для точного продолжения используй `last.pt` и `--resume`. В старом CV после настоящего OOM размер микробатча сбрасывается, фикс в репозитории сохраняет уменьшенный размер до успешного шага.
- Метрики: F1-PN = `f1_score(labels=[-1,1], macro, zero_division=0)`; Macro F1 по [-1,0,1]. Референсы: E1b 43.78, E2 47.55, E3b dynamic 48.39/58.29. Бутстрэп 10000×, seed 42, по 2144 уникальным предложениям, парный с E3b dynamic.
- E5d: веса подгоняются внутри select (`fit_weights(..., source=variant)`); refit проверяет `weights.json` `train_sha256 == sha256(oof.tsv)` и `folds_sha256`.
- Пауза чанками (`paused`) ≠ завершение фолда: продолжайте тем же этапом с `--resume`, пока не увидите `already done`.

## Проверки

- `python3 -m py_compile baselines/rusentne/frida_e5.py` и `ruff check` — чисто (Mac).
- `tests/test_frida_e5.py` — 13 тестов, зелёные на VM **на текущем коде** (проверено 2026-12-18 после всех фиксов: `python -m pytest tests/test_frida_e5.py -q` внутри `/content/nlp_project`).
- В `/content/e5-pilot-check` на VM прошли 17 тестов с исправлениями refit и OOM, включая `tests/test_frida_e5_pilot.py`. При загрузке fold0 last.pt через исправленный загрузчик совпали все вероятности на 64 строках третьей эпохи. Для будущего ускорения проверь `extract_features(..., prefix_cache=True)` внутри `eval_probs` на полном фолде. В основном прогоне оставили `False`.
