# ДЗ 3. Вызов инструментов с Qwen3.5-0.8B

Петров Виктор Иванович, М05-602б

На dev лучший результат у LoRA с рангом 16. Модель правильно выбрала функции и передала аргументы в 240 запросах из 300.

[Отчёт](report.md) · [Результаты экспериментов](experiments.csv) · [Адаптер r16](https://github.com/slarkomage/llm-mipt-hw3/releases/download/v1.0/r16.zip)

## Проверка ответов

Для запуска нужна папка `data` из `homeworks/hw03_lora_tools` курса. Скопируйте её в корень проекта и распакуйте туда же `r16.zip`. Файл `adapter_config.json` должен лежать в каталоге `r16`.

Эксперименты проходили в Colab на Tesla T4 с PyTorch 2.14.1+cu130. Команды ниже создают новые файлы, чтобы их можно было сравнить с ответами в репозитории. Декодирование жадное, по 16 запросов в батче.

```bash
python -m pip install -r requirements.txt
python predict.py --adapter none --input data/test_inputs.jsonl --output check_base.jsonl
python predict.py --adapter ./r16 --input data/test_inputs.jsonl --output check_r16.jsonl
python predict.py --adapter ./r16 --input data/dev.jsonl --output check_dev.jsonl
python score.py --pred check_dev.jsonl --ref data/dev.jsonl --errors errors.jsonl
```

## Обучение

`python run.py` оценивает базовую модель с нулём и тремя примерами, обучает четыре адаптера и выбирает лучший по точности на dev. Название выбранного варианта сохраняется в `work/winner`. Скрипт пропускает готовые этапы. Для полного повторения эксперимента запустите его в копии проекта без `work` и `test_answers*.jsonl`.

Отдельные варианты можно обучить независимо.

```bash
python train.py r8
python train.py r16
python train.py attn
python train.py qlora
```

После обучения путь к адаптеру ранга 16 для `predict.py` будет `work/r16`. Для проверки базовой модели с тремя примерами передайте `--adapter none --few`.

Данные курса взяты из [xLAM](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) (CC BY 4.0). Для обучения и примеров в промпте использован только `train.jsonl`. Метрику считает `score.py` из задания.
