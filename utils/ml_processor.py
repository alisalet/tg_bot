import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.preprocessing import LabelEncoder


class MLProcessor:
    def analyze_ml_potential(self, df):
        analysis = []
        analysis.append('Анализ ML потенциала\n')

        numeric_cols = df.select_dtypes(include=['number']).columns
        categorical_cols = df.select_dtypes(include=['object']).columns

        analysis.append(f'Общая информация:')
        analysis.append(f'- Всего колонок: {df.shape[1]}')
        analysis.append(f'- Числовых колонок: {len(numeric_cols)}')
        analysis.append(f'- Категориальных колонок: {len(categorical_cols)}')
        analysis.append(f'- Всего строк: {df.shape[0]}\n')

        if len(numeric_cols) < 2:
            analysis.append('Недостаточно данных для ML')
            analysis.append('Нужно хотя бы 2 числовые колонки')
            return '\n'.join(analysis)

        analysis.append('Потенциальные целевые переменные:')
        target_suggestions = self.suggest_targets(df)
        for i, suggestion in enumerate(target_suggestions[:5], 1):
            analysis.append(f'{i}. {suggestion}')

        analysis.append(f'\nТип ML задачи:')
        problem_type = self.detect_problem_type(df)
        analysis.append(f'- {problem_type}')

        analysis.append(f'\nРекомендуемые модели:')
        model_suggestions = self.suggest_models(problem_type)
        for model in model_suggestions:
            analysis.append(f'- {model}')

        analysis.append(f'\nРекомендации по предобработке:')
        preprocessing_tips = self.get_preprocessing_tips(df)
        for tip in preprocessing_tips:
            analysis.append(f'- {tip}')

        return '\n'.join(analysis)

    def suggest_targets(self, df):
        suggestions = []
        numeric_cols = df.select_dtypes(include=['number']).columns

        for col in numeric_cols:
            unique_ratio = df[col].nunique() / len(df)
            null_ratio = df[col].isnull().sum() / len(df)

            score = 0
            if null_ratio < 0.1:
                score += 2
            if 0.02 < unique_ratio < 0.95:
                score += 2
            if unique_ratio <= 0.01:
                score += 1
            elif unique_ratio < 0.1:
                score += 2
            else:
                score += 1

            if score >= 3:
                if unique_ratio <= 0.01:
                    suggestions.append(f'{col} - бинарная классификация (очень мало уникальных значений)')
                elif unique_ratio < 0.1:
                    suggestions.append(f'{col} - мультикласс классификация ({df[col].nunique()} классов)')
                else:
                    suggestions.append(f'{col} - регрессия (непрерывные значения)')

        return sorted(suggestions, key=lambda x: len(x), reverse=True)[:7]

    def detect_problem_type(self, df):
        numeric_cols = df.select_dtypes(include=['number']).columns

        if len(numeric_cols) == 0:
            return 'Кластеризация (нет числовых колонок для предсказания)'

        for col in numeric_cols:
            unique_ratio = df[col].nunique() / len(df)
            if unique_ratio <= 0.01:
                return 'Бинарная классификация (очень мало уникальных значений)'
            elif unique_ratio < 0.1:
                return f'Мультикласс классификация ({df[col].nunique()} классов)'
            else:
                return 'Регрессия (непрерывные значения)'

        return 'Смешанный тип (нужен анализ конкретной целевой переменной)'

    def suggest_models(self, problem_type):
        models = {
            'binary_classification': [
                'RandomForestClassifier',
                'LogisticRegression',
                'XGBoost',
                'SVM',
                'GradientBoostingClassifier'
            ],
            'multiclass_classification': [
                'RandomForestClassifier',
                'XGBoost',
                'CatBoost',
                'LightGBM',
                'SVM'
            ],
            'regression': [
                'RandomForestRegressor',
                'XGBoost',
                'LinearRegression',
                'GradientBoostingRegressor',
                'CatBoost'
            ],
            'clustering': [
                'KMeans',
                'DBSCAN',
                'Hierarchical Clustering',
                'Gaussian Mixture Models'
            ]
        }

        if 'бинарная' in problem_type.lower():
            return models['binary_classification']
        elif 'мультикласс' in problem_type.lower():
            return models['multiclass_classification']
        elif 'регрессия' in problem_type.lower():
            return models['regression']
        else:
            return models['clustering']

    def get_preprocessing_tips(self, df):
        tips = []

        total_nulls = df.isnull().sum().sum()
        if total_nulls > 0:
            tips.append(f'Заполнить {total_nulls} пропущенных значений')

        categorical_cols = df.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            tips.append(f'Закодировать {len(categorical_cols)} категориальных колонок')

        numeric_cols = df.select_dtypes(include=['number']).columns
        if len(numeric_cols) > 0:
            numeric_ranges = []
            for col in numeric_cols[:3]:
                col_range = df[col].max() - df[col].min()
                if col_range > 1000:
                    numeric_ranges.append(col)

            if numeric_ranges:
                tips.append(f'Масштабировать числовые колонки ({", ".join(numeric_ranges[:2])})')

        for col in df.select_dtypes(include=['number']).columns:
            if df[col].nunique() < 10:
                value_counts = df[col].value_counts()
                if len(value_counts) > 1:
                    max_count = value_counts.max()
                    min_count = value_counts.min()
                    if max_count / min_count > 5:
                        tips.append(f'Исправить дисбаланс в колонке {col}')
                        break

        if not tips:
            tips.append('Данные уже достаточно хороши для ML!')

        return tips