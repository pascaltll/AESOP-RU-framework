#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
МФТИ — Магистерская диссертация — Фаза 2
Воспроизведение пайплайна очистки и сегментации (SentenceSplitterAndCleaner) из Тезиса 1.
"""

import os
import re
import razdel
from transformers import AutoTokenizer
from tqdm import tqdm

MODEL_PATH = "../results/bart-full_baseline_00_seed_42"
DATA_DIR = "./data"

class SentenceSplitterAndCleanerFase2:
    def __init__(self, tokenizer, min_length_threshold=6):
        self.tokenizer = tokenizer
        self.min_length_threshold = min_length_threshold
    
    def _clean_and_split_text(self, texto):
        # Пайплайн регулярных выражений из оригинального файла funciones.py
        texto_limpio = re.sub(r'\.,', '. Ok999999999 ,', texto)
        texto_limpio = re.sub(r'\.;', '. Ok999999999 ', texto_limpio)
        texto_limpio = re.sub(r'\. ([a-zа-я])', r'. Ok999999999 \1', texto_limpio)
        texto_limpio = re.sub(r'(\w)([А-Я])', r'\1. \2', texto_limpio)
        
        # Удаление содержимого в квадратных скобках
        texto_sin_corchetes = re.sub(r'\[.*?\]', '', texto_limpio).strip()
        
        # Сегментация с помощью Razdel
        oraciones = [oracion.text for oracion in razdel.sentenize(texto_sin_corchetes)]
        
        # Восстановление пробелов и очистка временных маркеров
        oraciones_limpias = [re.sub(r'\s*Ok999999999', ' ', oracion).strip() for oracion in oraciones]
        return oraciones_limpias

    def process_file(self, input_path, output_path):
        print(f"📖 Обработка исходного файла: {os.path.basename(input_path)}")
        with open(input_path, 'r', encoding='utf-8') as f:
            lineas = f.readlines()
        
        oraciones_validas = []
        for linea in tqdm(lineas, desc="Прогресс фильтрации", ncols=90):
            if not linea.strip():
                continue
            
            # Разделение строки на предложения по оригинальной логике
            oraciones = self._clean_and_split_text(linea)
            for oracion in oraciones:
                # Фильтрация коротких строк на основе количества токенов модели
                tokens = self.tokenizer.encode(oracion, truncation=False)
                if len(tokens) >= self.min_length_threshold:
                    oraciones_validas.append(oracion)
        
        # Сохранение точной копии распределения Тезиса 1
        with open(output_path, 'w', encoding='utf-8') as out_f:
            for oracion in oraciones_validas:
                out_f.write(oracion + "\n")
        
        print(f"💾 Успешно сохранено предложений: {len(oraciones_validas)} -> {output_path}\n")

def main():
    print("=" * 75)
    print("🔬 ЗАПУСК ОФИЦИАЛЬНОГО ПРЕПРОЦЕССИНГА ТЕЗИСА 1 ДЛЯ ФАЗЫ 2")
    print("=" * 75)
    
    # Загрузка оригинального токенизатора для подсчета минимальной длины
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=False)
    processor = SentenceSplitterAndCleanerFase2(tokenizer=tokenizer, min_length_threshold=6)
    
    # Файлы конфигурации
    tareas = [
        {"input": f"{DATA_DIR}/Первый_жанр_исходная.txt", "output": f"{DATA_DIR}/test_clean_g1.txt"},
        {"input": f"{DATA_DIR}/Второй_жанр_исходная.txt", "output": f"{DATA_DIR}/test_clean_g2.txt"}
    ]
    
    for tarea in tareas:
        if os.path.exists(tarea["input"]):
            processor.process_file(tarea["input"], tarea["output"])
        else:
            print(f"❌ Ошибка: Файл {tarea['input']} не найден.")

if __name__ == "__main__":
    main()
