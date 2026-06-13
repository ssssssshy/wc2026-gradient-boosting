import os
import pickle
import numpy as np
import pandas as pd
import scipy.stats as stats

# ==============================================================================
# 1. ЗАГРУЗКА МОДЕЛИ И ДАННЫХ
# ==============================================================================
MODEL_PATH = "model/lightgbm_wc2026_model.pkl"
# Укажи здесь точное имя твоего итогового файла с фичами (csv или parquet)
DATA_PATH = "data/archive/df_modern.csv"

if not os.path.exists(MODEL_PATH):
    print(
        f"Ошибка: Файл модели '{MODEL_PATH}' не найден! Сначала сохраните модель через pickle."
    )
    exit()

print("Загрузка компонентов модели...")
with open(MODEL_PATH, "rb") as f:
    loaded_data = pickle.load(f)

model = loaded_data["model"]
features = loaded_data["features"]

print("Загрузка актуальной базы данных команд...")
# Если у тебя данные сохранены в другом формате (например, .parquet), замени на pd.read_parquet
if DATA_PATH.endswith(".csv"):
    df_modern = pd.read_csv(DATA_PATH)
elif DATA_PATH.endswith(".parquet"):
    df_modern = pd.read_parquet(DATA_PATH)
else:
    print("Неизвестный формат данных. Скрипт ожидает .csv или .parquet")
    exit()

# Кэшируем последние фичи для моментального доступа
team_last_features = {}
all_teams = df_modern["team"].unique()
for team in all_teams:
    hist = df_modern[df_modern["team"] == team].sort_values("date")
    if len(hist) > 0:
        team_last_features[team] = hist.iloc[-1]


# ==============================================================================
# 2. ФУНКЦИЯ РАСЧЕТА МАТЧА
# ==============================================================================
def calculate_match(team_A, team_B):
    last_A = team_last_features.get(team_A)
    last_B = team_last_features.get(team_B)

    if last_A is None:
        print(f"❌ Ошибка: Команда '{team_A}' не найдена в базе данных!")
        return False
    if last_B is None:
        print(f"❌ Ошибка: Команда '{team_B}' не найдена в базе данных!")
        return False

    t_elo_A = last_A["team_elo"]
    t_elo_B = last_B["team_elo"]

    # Фактор поля для ЧМ-2026
    is_home_A = 1 if team_A in ["USA", "Mexico", "Canada"] else 0
    is_home_B = 1 if team_B in ["USA", "Mexico", "Canada"] else 0

    # Строим векторы признаков
    feat_A = pd.DataFrame(
        [
            {
                "is_home": is_home_A,
                "team_elo": t_elo_A,
                "opp_elo": t_elo_B,
                "elo_diff": t_elo_A - t_elo_B,
                "team_avg_gf": last_A["team_avg_gf"],
                "team_avg_ga": last_A["team_avg_ga"],
                "opp_avg_gf": last_B["team_avg_gf"],
                "opp_avg_ga": last_B["team_avg_ga"],
                "tournament_weight": 4.0,
            }
        ]
    )

    feat_B = pd.DataFrame(
        [
            {
                "is_home": is_home_B,
                "team_elo": t_elo_B,
                "opp_elo": t_elo_A,
                "elo_diff": t_elo_B - t_elo_A,
                "team_avg_gf": last_B["team_avg_gf"],
                "team_avg_ga": last_B["team_avg_ga"],
                "opp_avg_gf": last_A["team_avg_gf"],
                "opp_avg_ga": last_A["team_avg_ga"],
                "tournament_weight": 4.0,
            }
        ]
    )

    lambda_A = model.predict(feat_A[features])[0]
    lambda_B = model.predict(feat_B[features])[0]

    # Матрица Пуассона для точного счета
    max_goals = 6
    goals_range = np.arange(max_goals)
    prob_A_goals = stats.poisson.pmf(goals_range, lambda_A)
    prob_B_goals = stats.poisson.pmf(goals_range, lambda_B)

    score_matrix = np.outer(prob_A_goals, prob_B_goals)

    prob_win_A = np.sum(np.tril(score_matrix, -1))
    prob_draw = np.sum(np.diagonal(score_matrix))
    prob_win_B = np.sum(np.triu(score_matrix, 1))

    max_idx = np.unravel_index(np.argmax(score_matrix), score_matrix.shape)

    print("\n" + "=" * 50)
    print(f"📊 ПРОГНОЗ: {team_A} vs {team_B}")
    print(f"Рейтинг Elo: {team_A} ({int(t_elo_A)}) | {team_B} ({int(t_elo_B)})")
    print(f"Ожидаемые голы (λ): {lambda_A:.2f} - {lambda_B:.2f}")
    print("-" * 50)
    print(f"🟢 Победа {team_A}: {prob_win_A * 100:.1f}%")
    print(f"🟡 Ничья: {prob_draw * 100:.1f}%")
    print(f"🔵 Победа {team_B}: {prob_win_B * 100:.1f}%")
    print("-" * 50)
    print(
        f"🎯 Самый вероятный счет: {max_idx[0]}:{max_idx[1]} (шанс {score_matrix[max_idx] * 100:.1f}%)"
    )
    print("=" * 50 + "\n")
    return True


# ==============================================================================
# 3. ИНТЕРАКТИВНЫЙ ИНТЕРФЕЙС
# ==============================================================================
print("\nСистема готова к работе! Для выхода введите 'exit'.")
print(
    "Важно: Вводите названия команд на английском (например: Сolombia, Spain, Germany).\n"
)

while True:
    team_1 = input("Введите первую команду (Хозяева/Команда А): ").strip()
    if team_1.lower() == "exit":
        print("Завершение работы.")
        break

    team_2 = input("Введите вторую команду (Гости/Команда Б): ").strip()
    if team_2.lower() == "exit":
        print("Завершение работы.")
        break

    if not team_1 or not team_2:
        print("❌ Имена команд не могут быть пустыми!")
        continue

    calculate_match(team_1, team_2)
