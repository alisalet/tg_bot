import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np
from pandas.api.types import is_categorical_dtype


class Visualizer:
    def get_available_plots(self, df, column):
        dtype = df[column].dtype
        plots = []

        if pd.api.types.is_numeric_dtype(dtype):
            plots.extend(['histogram', 'boxplot', 'scatter', 'line'])
        elif pd.api.types.is_bool_dtype(dtype):
            plots.extend(['barchart', 'piechart'])
        elif pd.api.types.is_object_dtype(dtype) or pd.api.types.is_categorical_dtype(dtype):
            unique_count = df[column].nunique()
            if unique_count <= 20:
                plots.extend(['barchart', 'piechart'])
            else:
                plots.append('barchart')

        numeric_cols = df.select_dtypes(include=['number']).columns
        if len(numeric_cols) >= 2 and pd.api.types.is_numeric_dtype(dtype):
            plots.append('correlation')

        return plots

    def create_plot(self, df, column, plot_type, second_column=None):
        if plot_type == 'correlation':
            return self.create_correlation_heatmap(df)

        plt.style.use('default')
        fig, ax = plt.subplots(figsize=(10, 6))

        if plot_type == 'histogram':
            if pd.api.types.is_bool_dtype(df[column]):
                value_counts = df[column].value_counts()
                value_counts.plot(kind='bar', ax=ax, color=['skyblue', 'lightcoral'])
                ax.set_title(f'Распределение: {column}')
                ax.set_xlabel(column)
                ax.set_ylabel('Количество')
                ax.tick_params(axis='x', rotation=0)
            else:
                df[column].hist(ax=ax, bins=20, alpha=0.7)
                ax.set_title(f'Гистограмма: {column}')
                ax.set_xlabel(column)
                ax.set_ylabel('Частота')

        elif plot_type == 'boxplot':
            df.boxplot(column=column, ax=ax)
            ax.set_title(f'Ящик с усами: {column}')

        elif plot_type == 'barchart':
            if pd.api.types.is_bool_dtype(df[column]):
                value_counts = df[column].value_counts()
                colors = ['skyblue', 'lightcoral']
            else:
                value_counts = df[column].value_counts().head(10)
                colors = None

            value_counts.plot(kind='bar', ax=ax, color=colors)
            ax.set_title(f'Столбчатая диаграмма: {column}')
            ax.tick_params(axis='x', rotation=45)

        elif plot_type == 'piechart':
            if pd.api.types.is_bool_dtype(df[column]):
                value_counts = df[column].value_counts()
                labels = ['True', 'False']
            else:
                value_counts = df[column].value_counts().head(8)
                labels = None

            value_counts.plot(kind='pie', ax=ax, autopct='%1.1f%%', labels=labels)
            ax.set_title(f'Круговая диаграмма: {column}')
            ax.set_ylabel('')

        elif plot_type == 'scatter' and second_column:
            ax.scatter(df[column], df[second_column], alpha=0.6)
            ax.set_title(f'Диаграмма рассеяния: {column} и {second_column}')
            ax.set_xlabel(column)
            ax.set_ylabel(second_column)

        elif plot_type == 'line':
            if pd.api.types.is_datetime64_any_dtype(df[column]):
                sorted_df = df.sort_values(column)
                if second_column:
                    ax.plot(sorted_df[column], sorted_df[second_column])
                    ax.set_title(f'Линейный график: {second_column} по {column}')
                    ax.set_xlabel(column)
                    ax.set_ylabel(second_column)
            else:
                if second_column:
                    ax.plot(df[column], df[second_column])
                    ax.set_title(f'Линейный график: {second_column} по {column}')
                    ax.set_xlabel(column)
                    ax.set_ylabel(second_column)

        plt.tight_layout()
        os.makedirs('temp', exist_ok=True)
        plot_path = f'temp/plot_{column}_{plot_type}.png'
        plt.savefig(plot_path, dpi=100, bbox_inches='tight')
        plt.close()

        return plot_path

    def create_correlation_heatmap(self, df):
        numeric_df = df.select_dtypes(include=['number'])

        if len(numeric_df.columns) < 2:
            return None

        plt.figure(figsize=(10, 8))
        correlation_matrix = numeric_df.corr()

        mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
        sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='Spectral', center=0,
                    square=True, fmt='.2f', cbar_kws={"shrink": .8})

        plt.title('Матрица корреляций', pad=20)
        plt.tight_layout()

        plot_path = 'temp/correlation_heatmap.png'
        plt.savefig(plot_path, dpi=100, bbox_inches='tight')
        plt.close()

        return plot_path

    def get_plot_type_name(self, plot_type):
        names = {
            'histogram': 'Гистограмма',
            'boxplot': 'Ящик с усами',
            'barchart': 'Столбчатая диаграмма',
            'piechart': 'Круговая диаграмма',
            'scatter': 'Диаграмма рассеяния',
            'line': 'Линейный график',
            'correlation': 'Тепловая карта корреляций'
        }
        return names.get(plot_type, plot_type)