import logging
import os
import pandas as pd
import uuid
import glob
import time
import asyncio
import telegram
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes, CallbackQueryHandler
from telegram import ReplyKeyboardMarkup, KeyboardButton, InlineKeyboardButton, InlineKeyboardMarkup
from dotenv import load_dotenv
from utils.data_analyzer import DataAnalyzer
from utils.data_cleaner import DataCleaner
from utils.visualizer import Visualizer
from utils.ml_processor import MLProcessor

load_dotenv()

logging.basicConfig(
    format='%(asctime)s-%(name)s-%(levelname)s-%(message)s',
    level=logging.INFO
)


class DataScienceBot:
    def __init__(self, token: str):
        self.application = Application.builder().token(token).build()
        self.analyzer = DataAnalyzer()
        self.cleaner = DataCleaner()
        self.visualizer = Visualizer()
        self.ml_processor = MLProcessor()

        self.TEMP_DIR = 'temp'
        self.MAX_FILE_AGE = 3600
        self.logger = logging.getLogger(__name__)

        self.setup_handlers()

    def get_menu_keyboard(self):
        keyboard = [
            [KeyboardButton('Анализ данных'), KeyboardButton('Очистка данных')],
            [KeyboardButton('Визуализация'), KeyboardButton('ML анализ')],
            [KeyboardButton('Помощь'), KeyboardButton('Главное меню')]
        ]
        return ReplyKeyboardMarkup(keyboard, resize_keyboard=True)

    def setup_handlers(self):
        self.application.add_handler(CommandHandler('start', self.start_command))
        self.application.add_handler(CommandHandler('help', self.help_command))
        self.application.add_handler(CommandHandler('analyze', self.analyze_command))
        self.application.add_handler(CommandHandler('clean', self.clean_command))
        self.application.add_handler(CommandHandler('visualize', self.visualize_start_command))
        self.application.add_handler(CommandHandler('ml', self.ml_command))

        self.application.add_handler(CallbackQueryHandler(self.clean_toggle_handler, pattern='^clean_toggle:'))
        self.application.add_handler(CallbackQueryHandler(self.clean_apply_handler, pattern='^clean_apply:'))
        self.application.add_handler(CallbackQueryHandler(self.clean_cancel_handler, pattern='^clean_cancel:'))

        self.application.add_handler(CallbackQueryHandler(self.viz_column_handler, pattern='^viz_column:'))
        self.application.add_handler(CallbackQueryHandler(self.viz_plot_handler, pattern='^viz_plot:'))
        self.application.add_handler(CallbackQueryHandler(self.viz_scatter_handler, pattern='^viz_scatter:'))
        self.application.add_handler(CallbackQueryHandler(self.viz_back_handler, pattern='^viz_back:'))
        self.application.add_handler(CallbackQueryHandler(self.viz_page_handler, pattern='^viz_page:'))
        self.application.add_handler(CallbackQueryHandler(self.viz_numeric_page_handler, pattern='^viz_numeric_page:'))

        self.application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self.handle_message))
        self.application.add_handler(MessageHandler(filters.Document.ALL, self.handle_document))
        self.application.add_error_handler(self.error_handler)

    async def start_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        user = update.effective_user
        text = f"""Привет {user.first_name}! Я Data Science бот

Анализ данных в один клик!

📁 Поддерживаемые форматы:
- CSV файлы (.csv)  
- Excel файлы (.xlsx, .xls)

📄 Используй меню ниже:
Анализ данных - детальный анализ
Очистка данных - интерактивная очистка  
Визуализация - графики и тепловые карты
ML анализ - анализ машинного обучения

Или используй команды: /analyze, /clean, /visualize, /ml"""
        await update.message.reply_text(text, reply_markup=self.get_menu_keyboard())

    async def help_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        text = """Data Science Bot-все команды:

Анализ данных - детальный анализ
Очистка данных - интерактивная очистка  
Визуализация - графики и тепловые карты
ML анализ - анализ машинного обучения

📁 Поддерживаемые форматы:
- CSV файлы (.csv)
- Excel файлы (.xlsx, .xls)

Рабочий процесс:
1. Загрузи файл
2. Выбери нужную команду
3. Получи результат"""
        await update.message.reply_text(text, reply_markup=self.get_menu_keyboard())

    async def analyze_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if context.user_data.get('current_df') is None:
            await update.message.reply_text('Сначала загрузи файл', reply_markup=self.get_menu_keyboard())
            return

        await update.message.reply_text('Анализирую данные...')

        try:
            df = context.user_data['current_df']
            filename = context.user_data.get('original_filename', 'data.csv')
            analysis = self.analyzer.analyze_dataframe(df, filename)
            await update.message.reply_text(analysis, reply_markup=self.get_menu_keyboard())
        except MemoryError:
            await update.message.reply_text(
                'Недостаточно памяти для анализа файла. Попробуйте файл поменьше.',
                reply_markup=self.get_menu_keyboard()
            )
        except Exception as e:
            self.logger.error(f'Analysis error for user {update.effective_user.id}: {e}')
            await update.message.reply_text(
                f'Ошибка при анализе данных: {str(e)}',
                reply_markup=self.get_menu_keyboard()
            )

    async def clean_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if context.user_data.get('current_df') is None:
            await update.message.reply_text('Сначала загрузи файл', reply_markup=self.get_menu_keyboard())
            return

        df = context.user_data['current_df']

        problems = self.cleaner.detect_problems(df)
        cleaning_options = self.cleaner.get_cleaning_options(df)

        context.user_data['cleaning_options'] = cleaning_options
        context.user_data['clean_actions'] = {
            'remove_duplicates': True,
            'remove_empty_cols': True,
            'remove_constant_cols': True,
            'fill_numeric_nulls': True,
            'fill_text_nulls': True
        }

        problems_text = 'Обнаруженные проблемы в данных:\n\n'

        if not problems:
            problems_text += 'Проблем не обнаружено!\n'
        else:
            for problem in problems:
                problems_text += f'⚠️ {problem}\n'

        problems_text += '\nНастройте очистку:'

        keyboard = self._build_clean_keyboard(context.user_data['clean_actions'], cleaning_options)

        await update.message.reply_text(problems_text, reply_markup=InlineKeyboardMarkup(keyboard))

    def _build_clean_keyboard(self, clean_actions, cleaning_options):
        keyboard = []

        if cleaning_options['has_duplicates']:
            status = "✅" if clean_actions['remove_duplicates'] else "❌"
            keyboard.append([InlineKeyboardButton(
                f'{status} Удалить {cleaning_options['duplicates_count']} дубликатов',
                callback_data='clean_toggle:remove_duplicates'
            )])

        if cleaning_options['empty_cols_count'] > 0:
            status = "✅" if clean_actions['remove_empty_cols'] else "❌"
            keyboard.append([InlineKeyboardButton(
                f'{status} Удалить {cleaning_options['empty_cols_count']} пустых колонок',
                callback_data='clean_toggle:remove_empty_cols'
            )])

        if cleaning_options['constant_cols_count'] > 0:
            status = "✅" if clean_actions['remove_constant_cols'] else "❌"
            keyboard.append([InlineKeyboardButton(
                f'{status} Удалить {cleaning_options['constant_cols_count']} постоянных колонок',
                callback_data='clean_toggle:remove_constant_cols'
            )])

        if cleaning_options['numeric_nulls_count'] > 0:
            status = "✅" if clean_actions['fill_numeric_nulls'] else "❌"
            keyboard.append([InlineKeyboardButton(
                f'{status} Заполнить {cleaning_options['numeric_nulls_count']} пропусков в числовых колонках',
                callback_data='clean_toggle:fill_numeric_nulls'
            )])

        if cleaning_options['text_nulls_count'] > 0:
            status = "✅" if clean_actions['fill_text_nulls'] else "❌"
            keyboard.append([InlineKeyboardButton(
                f'{status} Заполнить {cleaning_options['text_nulls_count']} пропусков в текстовых колонках',
                callback_data='clean_toggle:fill_text_nulls'
            )])

        keyboard.append([])
        keyboard.append([
            InlineKeyboardButton('Применить очистку', callback_data='clean_apply:apply'),
            InlineKeyboardButton('❌ Отмена', callback_data='clean_cancel:cancel')
        ])

        return keyboard

    async def clean_toggle_handler(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        query = update.callback_query
        await query.answer()

        action_type = query.data.split(':')[1]
        clean_actions = context.user_data['clean_actions']
        cleaning_options = context.user_data['cleaning_options']

        clean_actions[action_type] = not clean_actions[action_type]
        context.user_data['clean_actions'] = clean_actions

        keyboard = self._build_clean_keyboard(clean_actions, cleaning_options)
        await query.edit_message_reply_markup(reply_markup=InlineKeyboardMarkup(keyboard))

    async def clean_apply_handler(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        query = update.callback_query
        await query.answer()

        df = context.user_data['current_df']
        clean_actions = context.user_data['clean_actions']

        await query.edit_message_text('Выполняю очистку...')

        try:
            result = self.cleaner.clean_dataframe_custom(df, clean_actions)
            stats = result['stats']

            report_parts = []
            report_parts.append('✅ Данные очищены!')
            report_parts.append(f'Размеры:')
            report_parts.append(f'До:{stats["original_shape"][0]}строк,{stats["original_shape"][1]}колонок')
            report_parts.append(f'После:{stats["cleaned_shape"][0]}строк,{stats["cleaned_shape"][1]}колонок')

            actions_performed = []
            if clean_actions['remove_duplicates'] and stats['duplicates_removed'] > 0:
                actions_performed.append(f'- Удалено {stats["duplicates_removed"]} дубликатов')
            if clean_actions['remove_empty_cols'] and stats['empty_cols_removed'] > 0:
                actions_performed.append(f'- Удалено {stats["empty_cols_removed"]} пустых колонок')
            if clean_actions['remove_constant_cols'] and stats['constant_cols_removed'] > 0:
                actions_performed.append(f'- Удалено {stats["constant_cols_removed"]} постоянных колонок')
            if clean_actions['fill_numeric_nulls'] and stats['numeric_filled']:
                for col, count in stats['numeric_filled'].items():
                    actions_performed.append(f'- Заполнено {count} пропусков в {col}')
            if clean_actions['fill_text_nulls'] and stats['text_filled']:
                for col, count in stats['text_filled'].items():
                    actions_performed.append(f'- Заполнено {count} пропусков в {col}')

            if actions_performed:
                report_parts.append('\nВыполненные действия:')
                report_parts.extend(actions_performed)
            else:
                report_parts.append('\nНе выполнено никаких действий')

            cleaned_filename = f"cleaned_{context.user_data.get('original_filename', 'data.csv')}"
            cleaned_filepath = os.path.join(self.TEMP_DIR, cleaned_filename)
            os.makedirs(self.TEMP_DIR, exist_ok=True)
            result['df_cleaned'].to_csv(cleaned_filepath, index=False)

            with open(cleaned_filepath, 'rb') as f:
                await context.bot.send_document(
                    chat_id=query.message.chat_id,
                    document=f,
                    filename=cleaned_filename,
                    caption='\n'.join(report_parts),
                    reply_markup=self.get_menu_keyboard()
                )

            os.remove(cleaned_filepath)
            await query.message.delete()

        except Exception as e:
            self.logger.error(f'Custom clean error for user {query.from_user.id}: {e}')
            await query.edit_message_text(f'Ошибка очистки: {str(e)}', reply_markup=self.get_menu_keyboard())

    async def clean_cancel_handler(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        query = update.callback_query
        await query.answer()

        await query.edit_message_text(
            'Очистка отменена',
            reply_markup=self.get_menu_keyboard()
        )

    async def visualize_start_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if context.user_data.get('current_df') is None:
            await update.message.reply_text('Сначала загрузи файл', reply_markup=self.get_menu_keyboard())
            return

        try:
            df = context.user_data['current_df']
            context.user_data['all_columns'] = df.columns.tolist()
            context.user_data['current_page'] = 0
            context.user_data['page_size'] = 10
            await self.show_columns_page(update, context)
        except Exception as e:
            self.logger.error(f'Visualization start error for user {update.effective_user.id}: {e}')
            await update.message.reply_text(f'Ошибка:{str(e)}', reply_markup=self.get_menu_keyboard())

    async def show_columns_page(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        all_columns = context.user_data['all_columns']
        current_page = context.user_data['current_page']
        page_size = context.user_data['page_size']

        start_idx = current_page * page_size
        end_idx = start_idx + page_size
        page_columns = all_columns[start_idx:end_idx]

        keyboard = []
        for column in page_columns:
            keyboard.append([InlineKeyboardButton(column, callback_data=f'viz_column:{column}')])

        nav_buttons = []
        if current_page > 0:
            nav_buttons.append(InlineKeyboardButton('◀️', callback_data=f'viz_page:{current_page - 1}'))
        if end_idx < len(all_columns):
            nav_buttons.append(InlineKeyboardButton('▶️', callback_data=f'viz_page:{current_page + 1}'))
        if nav_buttons:
            keyboard.append(nav_buttons)

        keyboard.append([InlineKeyboardButton('🔙 Назад', callback_data='viz_back:menu')])
        reply_markup = InlineKeyboardMarkup(keyboard)

        message_text = f'Выбери колонку (стр.{current_page + 1}):'
        if update.callback_query:
            await update.callback_query.edit_message_text(message_text, reply_markup=reply_markup)
        else:
            await update.message.reply_text(message_text, reply_markup=reply_markup)

    async def viz_page_handler(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        query = update.callback_query
        await query.answer()
        new_page = int(query.data.split(':')[1])
        context.user_data['current_page'] = new_page
        await self.show_columns_page(update, context)

    async def viz_back_handler(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        query = update.callback_query
        await query.answer()
        back_type = query.data.split(':')[1]

        if back_type == 'menu':
            await query.edit_message_text('Возвращаюсь в меню...', reply_markup=self.get_menu_keyboard())
        elif back_type == 'columns':
            context.user_data['current_page'] = 0
            await self.show_columns_page(update, context)
        elif back_type == 'plot_type':
            column = context.user_data['viz_column']
            df = context.user_data['current_df']
            available_plots = self.visualizer.get_available_plots(df, column)

            keyboard = []
            for plot_type in available_plots:
                plot_name = self.visualizer.get_plot_type_name(plot_type)
                keyboard.append([InlineKeyboardButton(plot_name, callback_data=f'viz_plot:{plot_type}')])
            keyboard.append([InlineKeyboardButton('🔙 Назад', callback_data='viz_back:columns')])

            reply_markup = InlineKeyboardMarkup(keyboard)
            await query.edit_message_text(f'Колонка:{column}\nВыбери тип графика:', reply_markup=reply_markup)

    async def viz_column_handler(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        query = update.callback_query
        await query.answer()
        column = query.data.split(':')[1]
        context.user_data['viz_column'] = column

        df = context.user_data['current_df']
        available_plots = self.visualizer.get_available_plots(df, column)

        if not available_plots:
            await query.edit_message_text(f'Для колонки "{column}" нет графиков')
            return

        keyboard = []
        for plot_type in available_plots:
            plot_name = self.visualizer.get_plot_type_name(plot_type)
            keyboard.append([InlineKeyboardButton(plot_name, callback_data=f'viz_plot:{plot_type}')])
        keyboard.append([InlineKeyboardButton('🔙 Назад', callback_data='viz_back:columns')])

        reply_markup = InlineKeyboardMarkup(keyboard)
        await query.edit_message_text(f'Колонка:{column}\nВыбери тип графика:', reply_markup=reply_markup)

    async def viz_plot_handler(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        query = update.callback_query
        await query.answer()
        plot_type = query.data.split(':')[1]
        column = context.user_data['viz_column']
        df = context.user_data['current_df']

        try:
            if plot_type in ['scatter', 'line']:
                numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
                numeric_cols = [col for col in numeric_cols if
                                col != column and not pd.api.types.is_bool_dtype(df[col])]
                if not numeric_cols:
                    await query.edit_message_text('Нет других числовых колонок')
                    return

                context.user_data['numeric_columns'] = numeric_cols
                context.user_data['current_numeric_page'] = 0
                context.user_data['current_plot_type'] = plot_type
                await self.show_numeric_columns_page(query, context)
            else:
                plot_path = self.visualizer.create_plot(df, column, plot_type)
                if plot_path is None:
                    await query.edit_message_text('Не удалось построить график')
                    return

                caption = f'График:{self.visualizer.get_plot_type_name(plot_type)}'
                if plot_type != 'correlation':
                    caption += f'\nКолонка:{column}'

                with open(plot_path, 'rb') as f:
                    await context.bot.send_photo(
                        chat_id=query.message.chat_id,
                        photo=f,
                        caption=caption,
                        reply_markup=self.get_menu_keyboard()
                    )
                os.remove(plot_path)
                await query.message.delete()
        except Exception as e:
            self.logger.error(f'Plot creation error for user {query.from_user.id}: {e}')
            await query.edit_message_text(f'Ошибка:{str(e)}')

    async def show_numeric_columns_page(self, query, context: ContextTypes.DEFAULT_TYPE):
        numeric_columns = context.user_data['numeric_columns']
        current_page = context.user_data['current_numeric_page']
        page_size = 8
        plot_type = context.user_data['current_plot_type']
        first_column = context.user_data['viz_column']

        start_idx = current_page * page_size
        end_idx = start_idx + page_size
        page_columns = numeric_columns[start_idx:end_idx]

        keyboard = []
        for column in page_columns:
            keyboard.append([InlineKeyboardButton(column, callback_data=f'viz_scatter:{plot_type}:{column}')])

        nav_buttons = []
        if current_page > 0:
            nav_buttons.append(InlineKeyboardButton('◀️', callback_data=f'viz_numeric_page:{current_page - 1}'))
        if end_idx < len(numeric_columns):
            nav_buttons.append(InlineKeyboardButton('▶️', callback_data=f'viz_numeric_page:{current_page + 1}'))
        if nav_buttons:
            keyboard.append(nav_buttons)

        keyboard.append([InlineKeyboardButton('🔙 Назад', callback_data='viz_back:plot_type')])
        reply_markup = InlineKeyboardMarkup(keyboard)

        await query.edit_message_text(
            f'График:{self.visualizer.get_plot_type_name(plot_type)}\n'
            f'Колонка:{first_column}\n'
            f'Выбери вторую колонку (стр.{current_page + 1}):',
            reply_markup=reply_markup
        )

    async def viz_numeric_page_handler(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        query = update.callback_query
        await query.answer()
        new_page = int(query.data.split(':')[1])
        context.user_data['current_numeric_page'] = new_page
        await self.show_numeric_columns_page(query, context)

    async def viz_scatter_handler(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        query = update.callback_query
        await query.answer()
        data_parts = query.data.split(':')
        plot_type = data_parts[1]
        second_column = data_parts[2]
        first_column = context.user_data['viz_column']
        df = context.user_data['current_df']

        try:
            plot_path = self.visualizer.create_plot(df, first_column, plot_type, second_column)
            with open(plot_path, 'rb') as f:
                await context.bot.send_photo(
                    chat_id=query.message.chat_id,
                    photo=f,
                    caption=f'График:{self.visualizer.get_plot_type_name(plot_type)}\n{first_column} vs {second_column}',
                    reply_markup=self.get_menu_keyboard()
                )
            os.remove(plot_path)
            await query.message.delete()
        except Exception as e:
            self.logger.error(f"Scatter plot error for user {query.from_user.id}: {e}")
            await query.edit_message_text(f'Ошибка:{str(e)}')

    async def ml_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if context.user_data.get('current_df') is None:
            await update.message.reply_text('Сначала загрузи файл!', reply_markup=self.get_menu_keyboard())
            return

        await update.message.reply_text('Анализирую ML потенциал...')

        try:
            df = context.user_data['current_df']
            analysis = self.ml_processor.analyze_ml_potential(df)
            await update.message.reply_text(analysis, reply_markup=self.get_menu_keyboard())
        except MemoryError:
            await update.message.reply_text(
                'Недостаточно памяти для ML анализа.',
                reply_markup=self.get_menu_keyboard()
            )
        except Exception as e:
            self.logger.error(f'ML analysis error for user {update.effective_user.id}: {e}')
            await update.message.reply_text(f'Ошибка ML анализа: {str(e)}', reply_markup=self.get_menu_keyboard())

    async def handle_document(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        document = update.message.document
        file_extension = document.file_name.lower().split('.')[-1]

        supported_formats = ['csv', 'xlsx', 'xls']
        if file_extension not in supported_formats:
            await update.message.reply_text(
                f'Поддерживаются только файлы: {", ".join(supported_formats)}',
                reply_markup=self.get_menu_keyboard()
            )
            return

        try:
            MAX_FILE_SIZE = 50 * 1024 * 1024
            if document.file_size > MAX_FILE_SIZE:
                await update.message.reply_text(
                    'Файл слишком большой. Максимальный размер: 50MB',
                    reply_markup=self.get_menu_keyboard()
                )
                return

            os.makedirs(self.TEMP_DIR, exist_ok=True)

            user_id = update.effective_user.id
            file_id = str(uuid.uuid4())[:8]
            safe_filename = f'user_{user_id}_{file_id}_{document.file_name}'
            file_path = os.path.join(self.TEMP_DIR, safe_filename)

            file = await document.get_file()
            await file.download_to_drive(file_path)

            try:
                if file_extension == 'csv':
                    df = pd.read_csv(file_path)
                elif file_extension in ['xlsx', 'xls']:
                    df = pd.read_excel(file_path, engine='openpyxl')

            except pd.errors.EmptyDataError:
                await update.message.reply_text(
                    'Файл пустой или не содержит данных',
                    reply_markup=self.get_menu_keyboard()
                )
                os.remove(file_path)
                return
            except pd.errors.ParserError:
                await update.message.reply_text(
                    'Ошибка чтения файла. Проверьте формат',
                    reply_markup=self.get_menu_keyboard()
                )
                os.remove(file_path)
                return
            except UnicodeDecodeError:
                try:
                    if file_extension == 'csv':
                        df = pd.read_csv(file_path, encoding='windows-1251')
                    else:
                        df = pd.read_excel(file_path, engine='openpyxl')
                except:
                    try:
                        if file_extension == 'csv':
                            df = pd.read_csv(file_path, encoding='cp866')
                        else:
                            df = pd.read_excel(file_path, engine='openpyxl')
                    except:
                        await update.message.reply_text(
                            'Проблема с кодировкой файла',
                            reply_markup=self.get_menu_keyboard()
                        )
                        os.remove(file_path)
                        return

            if df.empty:
                await update.message.reply_text(
                    'Файл не содержит данных',
                    reply_markup=self.get_menu_keyboard()
                )
                os.remove(file_path)
                return

            context.user_data['current_file'] = file_path
            context.user_data['current_df'] = df
            context.user_data['original_filename'] = document.file_name
            context.user_data['file_upload_time'] = time.time()
            context.user_data['file_format'] = file_extension

            await self.cleanup_old_files(user_id)

            await update.message.reply_text(
                f'Файл "{document.file_name}" успешно загружен!**\n\n'
                f'Формат: {file_extension.upper()}\n'
                f'Размер данных: {df.shape[0]} строк, {df.shape[1]} колонок\n'
                f'Выберите команду для анализа:',
                reply_markup=self.get_menu_keyboard()
            )

        except Exception as e:
            self.logger.error(f'File handling error for user {update.effective_user.id}: {e}')
            await update.message.reply_text(
                'Неизвестная ошибка при обработке файла.',
                reply_markup=self.get_menu_keyboard()
            )

    async def cleanup_old_files(self, user_id: int):
        try:
            pattern = os.path.join(self.TEMP_DIR, f"user_{user_id}_*")
            user_files = glob.glob(pattern)
            current_time = time.time()

            for file_path in user_files:
                if os.path.exists(file_path):
                    file_age = current_time - os.path.getctime(file_path)
                    if file_age > self.MAX_FILE_AGE:
                        os.remove(file_path)
                        self.logger.info(f'Удален старый файл: {file_path}')

        except Exception as e:
            self.logger.error(f'Error cleaning up files: {e}')

    async def cleanup_all_old_files(self):
        try:
            pattern = os.path.join(self.TEMP_DIR, "user_*")
            all_files = glob.glob(pattern)
            current_time = time.time()

            cleaned_count = 0
            for file_path in all_files:
                if os.path.exists(file_path):
                    file_age = current_time - os.path.getctime(file_path)
                    if file_age > self.MAX_FILE_AGE:
                        os.remove(file_path)
                        cleaned_count += 1
                        self.logger.info(f'Удален старый файл: {file_path}')

            if cleaned_count > 0:
                self.logger.info(f'Автоматически удалено {cleaned_count} старых файлов')

        except Exception as e:
            self.logger.error(f'Error in cleanup_all_old_files: {e}')

    async def handle_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        user_message = update.message.text

        button_commands = {
            'анализ данных': '/analyze',
            'очистка данных': '/clean',
            'визуализация': '/visualize',
            'ml анализ': '/ml',
            'помощь': '/help',
            'главное меню': '/start'
        }

        command = button_commands.get(user_message.lower())

        if command:
            if command == '/analyze':
                await self.analyze_command(update, context)
            elif command == '/clean':
                await self.clean_command(update, context)
            elif command == '/visualize':
                await self.visualize_start_command(update, context)
            elif command == '/ml':
                await self.ml_command(update, context)
            elif command == '/help':
                await self.help_command(update, context)
            elif command == '/start':
                await self.start_command(update, context)
        elif user_message.startswith('/'):
            if user_message == '/analyze':
                await self.analyze_command(update, context)
            elif user_message == '/clean':
                await self.clean_command(update, context)
            elif user_message == '/visualize':
                await self.visualize_start_command(update, context)
            elif user_message == '/ml':
                await self.ml_command(update, context)
            elif user_message == '/help':
                await self.help_command(update, context)
            elif user_message == '/start':
                await self.start_command(update, context)
            else:
                response = f'Неизвестная команда: {user_message}\nИспользуй меню или /help'
                await update.message.reply_text(response, reply_markup=self.get_menu_keyboard())
        else:
            response = f'Вы сказали: {user_message}\nИспользуй меню или /help'
            await update.message.reply_text(response, reply_markup=self.get_menu_keyboard())

    async def error_handler(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        error = context.error

        self.logger.error(f'Global error handler: {error}', exc_info=True)

        if isinstance(error, telegram.error.NetworkError):
            self.logger.warning('Network error occurred')
            return

        if isinstance(error, telegram.error.TimedOut):
            self.logger.warning('Request timed out')
            return

        if isinstance(error, telegram.error.Conflict):
            self.logger.error('Conflict error - possibly multiple bots running')
            return

        if update and hasattr(update, 'effective_user'):
            user_info = f'user {update.effective_user.id}'

            if isinstance(error, telegram.error.BadRequest):
                self.logger.error(f'BadRequest for {user_info}: {error}')
            else:
                try:
                    await context.bot.send_message(
                        chat_id=update.effective_chat.id,
                        text='Произошла непредвиденная ошибка. Попробуйте еще раз',
                        reply_markup=self.get_menu_keyboard()
                    )
                except:
                    pass

    def run(self):
        self.logger.info('Бот запущен...')

        asyncio.get_event_loop().run_until_complete(self.cleanup_all_old_files())

        self.application.run_polling()


if __name__ == '__main__':
    token = os.getenv('BOT_TOKEN')
    if not token:
        print('Ошибка:BOT_TOKEN не найден')
        exit(1)
    bot = DataScienceBot(token)
    bot.run()