import pandas as pd
import numpy as np


class DataCleaner:
    def clean_dataframe(self, df):
        original_shape = df.shape
        df_clean = df.copy()

        stats = {
            'original_shape': original_shape,
            'empty_cols_removed': 0,
            'duplicates_removed': 0,
            'constant_cols_removed': 0,
            'numeric_filled': {},
            'text_filled': {},
            'total_nulls_before': df.isnull().sum().sum(),
            'total_nulls_after': 0
        }

        empty_cols = df_clean.columns[df_clean.isnull().all()].tolist()
        df_clean = df_clean.dropna(axis=1, how='all')
        stats['empty_cols_removed'] = len(empty_cols)

        duplicates_removed = df_clean.duplicated().sum()
        df_clean = df_clean.drop_duplicates()
        stats['duplicates_removed'] = duplicates_removed

        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            null_count_before = df_clean[col].isnull().sum()
            if null_count_before > 0:
                df_clean[col] = df_clean[col].fillna(df_clean[col].median())
                null_count_after = df_clean[col].isnull().sum()
                stats['numeric_filled'][col] = null_count_before - null_count_after

        text_cols = df_clean.select_dtypes(include=['object']).columns
        for col in text_cols:
            null_count_before = df_clean[col].isnull().sum()
            if null_count_before > 0:
                df_clean[col] = df_clean[col].fillna(
                    df_clean[col].mode()[0] if not df_clean[col].mode().empty else 'Unknown'
                )
                null_count_after = df_clean[col].isnull().sum()
                stats['text_filled'][col] = null_count_before - null_count_after

        constant_cols = [col for col in df_clean.columns if df_clean[col].nunique() == 1]
        df_clean = df_clean.drop(columns=constant_cols)
        stats['constant_cols_removed'] = len(constant_cols)

        stats['cleaned_shape'] = df_clean.shape
        stats['total_nulls_after'] = df_clean.isnull().sum().sum()
        stats['total_filled'] = stats['total_nulls_before'] - stats['total_nulls_after']

        return {
            'df_cleaned': df_clean,
            'stats': stats
        }

    def detect_problems(self, df):
        problems = []

        total_nulls = df.isnull().sum().sum()
        if total_nulls > 0:
            problems.append(f'Пропуски в данных: {total_nulls} пропущенных значений')

        duplicates = df.duplicated().sum()
        if duplicates > 0:
            problems.append(f'Дубликаты: {duplicates} повторяющихся строк')

        empty_cols = df.columns[df.isnull().all()].tolist()
        if empty_cols:
            problems.append(f'Пустые колонки: {len(empty_cols)} колонок полностью пустых')

        constant_cols = [col for col in df.columns if df[col].nunique() == 1]
        if constant_cols:
            problems.append(f'Постоянные колонки: {len(constant_cols)} колонок с одним значением')

        numeric_nulls = df.select_dtypes(include=[np.number]).isnull().sum().sum()
        if numeric_nulls > 0:
            problems.append(f'Пропуски в числовых колонках: {numeric_nulls} пропусков')

        text_nulls = df.select_dtypes(include=['object']).isnull().sum().sum()
        if text_nulls > 0:
            problems.append(f'Пропуски в текстовых колонках: {text_nulls} пропусков')

        return problems

    def get_cleaning_options(self, df):
        options = {
            'has_duplicates': False,
            'duplicates_count': 0,
            'empty_cols_count': 0,
            'constant_cols_count': 0,
            'numeric_nulls_count': 0,
            'text_nulls_count': 0
        }

        options['duplicates_count'] = df.duplicated().sum()
        options['has_duplicates'] = options['duplicates_count'] > 0

        options['empty_cols_count'] = len(df.columns[df.isnull().all()].tolist())
        options['constant_cols_count'] = len([col for col in df.columns if df[col].nunique() == 1])
        options['numeric_nulls_count'] = df.select_dtypes(include=[np.number]).isnull().sum().sum()
        options['text_nulls_count'] = df.select_dtypes(include=['object']).isnull().sum().sum()

        return options

    def clean_dataframe_custom(self, df, clean_actions):
        original_shape = df.shape
        df_clean = df.copy()

        stats = {
            'original_shape': original_shape,
            'empty_cols_removed': 0,
            'duplicates_removed': 0,
            'constant_cols_removed': 0,
            'numeric_filled': {},
            'text_filled': {},
            'total_nulls_before': df.isnull().sum().sum(),
            'total_nulls_after': 0
        }

        if clean_actions.get('remove_empty_cols', True):
            empty_cols = df_clean.columns[df_clean.isnull().all()].tolist()
            df_clean = df_clean.dropna(axis=1, how='all')
            stats['empty_cols_removed'] = len(empty_cols)

        if clean_actions.get('remove_duplicates', True):
            duplicates_removed = df_clean.duplicated().sum()
            df_clean = df_clean.drop_duplicates()
            stats['duplicates_removed'] = duplicates_removed

        if clean_actions.get('fill_numeric_nulls', True):
            numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                null_count_before = df_clean[col].isnull().sum()
                if null_count_before > 0:
                    df_clean[col] = df_clean[col].fillna(df_clean[col].median())
                    null_count_after = df_clean[col].isnull().sum()
                    stats['numeric_filled'][col] = null_count_before - null_count_after

        if clean_actions.get('fill_text_nulls', True):
            text_cols = df_clean.select_dtypes(include=['object']).columns
            for col in text_cols:
                null_count_before = df_clean[col].isnull().sum()
                if null_count_before > 0:
                    df_clean[col] = df_clean[col].fillna(
                        df_clean[col].mode()[0] if not df_clean[col].mode().empty else 'Unknown'
                    )
                    null_count_after = df_clean[col].isnull().sum()
                    stats['text_filled'][col] = null_count_before - null_count_after

        if clean_actions.get('remove_constant_cols', True):
            constant_cols = [col for col in df_clean.columns if df_clean[col].nunique() == 1]
            df_clean = df_clean.drop(columns=constant_cols)
            stats['constant_cols_removed'] = len(constant_cols)

        stats['cleaned_shape'] = df_clean.shape
        stats['total_nulls_after'] = df_clean.isnull().sum().sum()
        stats['total_filled'] = stats['total_nulls_before'] - stats['total_nulls_after']

        return {
            'df_cleaned': df_clean,
            'stats': stats
        }