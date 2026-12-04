# План слайдов: Team 12, Paper 8 — Bates (1996)

15 минут, шаблон курса 2 / 3 / 5 / 3 / 2. Слайды на английском. На каждом слайде одна идея и не больше одной формулы. У каждого теста p-value или t-статистика. Числа на слайдах — только макросы `\V{key}` из `slides/gen/values.tex`, их пишет `src/build_docs.py`.

Текст выступления: `speech.md`. Вопросы: `qa.md`. Докладчики: `slides/ROLES.md` (заполняет команда).

**Тайминг (сумма 14:30, запас 30 с):** Problem 2:00 (слайды 1–3) · Method 3:00 (4–5) · Results & reproduction 5:00 (6–10) · Critique 3:00 (11–13) · Next steps 1:30 (14).

---

## Основные слайды

| # | Заголовок (EN) | Что показать | Формула (≤ 1) | Ключевые числа | Время |
|---|---|---|---|---|---|
| 1 | **Jumps and Stochastic Volatility — Bates (1996)** | Team 12, Paper 8, состав, ссылка на репозиторий, «RFS 9(1), DM options 1984–1991» | — | — | 0:15 |
| 2 | **What breaks: one σ cannot fit every strike** | Одна картинка: улыбка IV по денежности у BTC (наша среда с типичной формой) и пунктиром горизонтальная линия «Black–Scholes: one σ». Подпись: «the tails are fatter than lognormal» | — | эксцесс улыбки нашей типичной среды | 0:50 |
| 3 | **Two suspects and a test** | Слева «volatile volatility (Heston)», справа «rare jumps (Merton)». Посередине — схема профиля эксцесса по срочности: SV ↑, jumps ↓. Внизу тезис одной фразой и шаг «time-series discipline» | — | — | 0:55 |
| 4 | **The model nests both** | Лестница подмоделей BS → DV → DVJD → SV → SVJD; что добавляет каждая ступень | `dS/S = (b − λ*k̄*)dt + √V dZ + k dq` | — | 1:30 |
| 5 | **How Bates tests it — and our check of the engine** | Схема: панель цен → V_t на каждую среду + общие θ (NL-GLS) → вопрос «совпадают ли α, σ_v из опционов с рядом {V_t}?». Штамп справа: «Our pricer reproduces Table 1: 25/25 prices, max error {{us.table1.maxdiff}}¢» | — | max \|diff\| Table 1; миры J / SV: доля отвержений | 1:30 |
| 6 | **Bates’ answer on the mark** | Мини-таблица статьи: σ_v options .285 против series .140; half-life 6.4 против 2.3 мес.; SVC rejected p < 1e−16; SVJDC: λ* = .55/yr, δ = 7.6% | — | из `paper_numbers.yaml` | 0:50 |
| 7 | **Our replication next to the paper (required)** | Рисунок 3 статьи (оцифрован) и наш на одних осях: X = V/mean(V), Y = доля. Гамма по параметрам из опционов против гистограммы ряда | — | σ_v options / series, p SVC | 1:30 |
| 8 | **Paper vs us** | Компактная таблица R3–R13 из `paper_vs_us`: статья / мы / совпадение | — | см. таблицу | 1:10 |
| 9 | **Can a time series see the jumps? (upgrade)** | Слева: Table 7 — эксцесс со всеми неделями и без крупнейшей (Плаза против нашей недели). Справа: кривая мощности теста «нет скачков» от числа недель (U4) | — | эксцесс до/после; мощность при T = 104, 385; лет до 80% | 0:50 |
| 10 | **Which maturity profile does bitcoin show? (upgrade)** | Эксцесс по срочности (BKM) у BTC от 1 дня до 6 месяцев; поверх — профили подогнанных SV и SVJD (U1) | — | наклон профиля; какая модель ближе | 0:40 |
| 11 | **The price model is not the hedge model (upgrade)** | Два столбика по моделям BS / SV / SVJD: ошибка цены на неделю вперёд и SD ошибки дельта-хеджа (U2) | — | RMSE в тиках; SD хеджа | 1:00 |
| 12 | **Critique** | 4–5 пунктов: две срочности; λ* ≠ λ и Плаза как запланированная новость; LR на границе и p < 1e−16; нестабильность параметров; «currency ≠ index» | — | — | 1:00 |
| 13 | **Could this be overfitted?** | Автор: LR вложенных моделей, временной ряд, подвыборки. Мы: симуляции, вне выборки, предрегистрация, chi-bar², реестр спецификаций | — | ложные скачки в мире SV; OOS-рост ошибки | 1:00 |
| 14 | **Next steps and the answer** | 3 месяца: two-factor SV, Kou-скачки, S&P/FX-опционы, премии за скачок (Pan 2002). Итоговая фраза ответа | — | — | 1:30 |

---

## Backup

| # | Заголовок | Содержимое |
|---|---|---|
| B1 | Pricing by Fourier inversion | CF Bates, Gil-Pelaez, little Heston trap, квадратура; почему одна CF на все страйки |
| B2 | Table 1 in full | 25 + 25 + 25 цен: статья и мы; American approximation (U7) |
| B3 | Data and conventions | Deribit: окно, квартальные срочности, F из базиса, тест по `iv`, фильтры, 40 групп |
| B4 | Simulations with known truth | Миры J / SV / BS: восстановление параметров, размер и мощность |
| B5 | Full paper-vs-us table | R1–R14 с объяснениями расхождений |
| B6 | Parameter instability | Аналог Table 4 по полугодиям |
| B7 | Does the estimator matter? | OLS против GLS против IV-loss (U3) |
| B8 | The mark today | $/DM-эквивалент 1999–2026: Table 7 и EVZ-CIR (U5) |
| B9 | Volatility risk premium | ξ = β − β*; DVOL² против реализованной дисперсии (U6) |
| B10 | We read the paper closely | Несогласованности в таблицах статьи (`paper_numbers.yaml`) |
| B11 | ETH | R3–R9 на ETH (U8) |

---

## Правила оформления

- Наш рисунок и рисунок статьи — на одинаковых осях. Если оси статьи в других единицах, нормируем обе кривые и пишем об этом на слайде.
- Подпись к каждому рисунку: источник (`results/<run_id>/...`) и что нормировано.
- Тики Deribit (0.0001 BTC) и тики DM (0.01 ¢) — переводить ошибки в «тики», тогда сравнение честное.
- Если числа не помещаются, детали уходят в backup, а основной слайд оставляет одно число и вывод.
- В подвале основного слайда — имя докладчика (как в раунде 2).
