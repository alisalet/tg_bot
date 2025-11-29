import pandas as pd
import numpy as np


class DataAnalyzer:
    def analyze_dataframe(self, df, filename):
        analysis = []
        analysis.append(f'Анализ:{filename}')
        analysis.append(f'Размер:{df.shape[0]}строк,{df.shape[1]}колонок')

        total_null = df.isnull().sum().sum()
        analysis.append(f'Пропуски:{total_null}')

        analysis.append('Типы данных:')
        for col in df.columns:
            dtype = str(df[col].dtype)
            null_count = df[col].isnull().sum()
            unique_count = df[col].nunique()
            analysis.append(f'{col}:{dtype}(пропусков:{null_count},уникальных:{unique_count})')

        analysis.append('Числовые колонки:')
        numeric_cols = df.select_dtypes(include=['number']).columns
        if len(numeric_cols) > 0:
            for col in numeric_cols[:5]:
                stats = df[col].describe()
                analysis.append(f'{col}:mean={stats["mean"]:.2f},min={stats["min"]:.2f},max={stats["max"]:.2f}')
        else:
            analysis.append('Нет числовых колонок')

        return '\n'.join(analysis)

    def detect_problems(self, df):
        problems = []

        null_cols = df.columns[df.isnull().any()].tolist()
        if null_cols:
            problems.append(f'Пропуски в колонках:{null_cols}')

        high_null_cols = [col for col in df.columns if df[col].isnull().mean() > 0.5]
        if high_null_cols:
            problems.append(f'Много пропусков(>50%):{high_null_cols}')

        constant_cols = [col for col in df.columns if df[col].nunique() == 1]
        if constant_cols:
            problems.append(f'Постоянные колонки:{constant_cols}')

        return problems