#!/usr/bin/env python3
import argparse
import sys
from helper.utils import *
import pandas as pd
import os
import math
from collections import Counter
from tqdm import tqdm
import logging
import torch
import time
from datetime import datetime, timedelta

# Configurar logging limpio
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

parser = argparse.ArgumentParser(description='AESOP Data Processor - Con Medidor de Progreso')
parser.add_argument("--input_dir", "-i", help="the input directory", type=str, required=True)
parser.add_argument("--output_dir", "-o", help="the output directory", type=str, required=True)
parser.add_argument("--use_template", choices=["Y", "N"], help="if we are using template as the syntactic signal", required=True)
parser.add_argument("--gpu_id", type=int, default=0, help="GPU ID to use (0 or 1)")
args = parser.parse_args()

class ProgressTracker:
    """Clase para trackear el progreso total del procesamiento"""
    def __init__(self, total_splits=3):
        self.total_splits = total_splits
        self.completed_splits = 0
        self.start_time = time.time()
        self.split_times = []
        
    def start_split(self, split_name):
        """Inicia el tracking de un split"""
        self.current_split = split_name
        self.split_start_time = time.time()
        print(f"\n🎯 {'='*60}")
        print(f"🎯 INICIANDO: {split_name.upper()}")
        print(f"🎯 {'='*60}")
        
    def end_split(self, success=True):
        """Finaliza el tracking de un split"""
        split_time = time.time() - self.split_start_time
        self.split_times.append(split_time)
        self.completed_splits += 1
        
        status = "✅ ÉXITO" if success else "❌ FALLADO"
        print(f"\n🎯 {status} | Tiempo: {split_time:.1f}s | Progreso: {self.completed_splits}/{self.total_splits}")
        
    def get_global_progress(self):
        """Obtiene el progreso global y tiempo estimado"""
        if self.completed_splits == 0:
            return 0, "Calculando..."
        
        elapsed = time.time() - self.start_time
        avg_time_per_split = sum(self.split_times) / len(self.split_times)
        remaining_splits = self.total_splits - self.completed_splits
        estimated_remaining = avg_time_per_split * remaining_splits
        
        progress_percent = (self.completed_splits / self.total_splits) * 100
        
        # Formatear tiempo restante
        if estimated_remaining > 3600:
            eta_str = f"{estimated_remaining/3600:.1f}h"
        elif estimated_remaining > 60:
            eta_str = f"{estimated_remaining/60:.1f}m"
        else:
            eta_str = f"{estimated_remaining:.0f}s"
            
        return progress_percent, eta_str

# --- FUNCIONES SECUENCIALES ---
def load_sentences(file_path):
    """Carga oraciones desde un archivo"""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            sentences = [line.strip() for line in f if line.strip()]
        
        # Filtrar oraciones muy largas
        filtered_sentences = []
        for sent in sentences:
            words = sent.split()
            if len(words) <= 100:
                filtered_sentences.append(sent)
            else:
                logging.warning(f"Oración demasiado larga ({len(words)} palabras), omitiendo: {sent[:50]}...")
        
        logging.info(f"📖 Cargadas {len(filtered_sentences)}/{len(sentences)} oraciones válidas de {file_path}")
        return filtered_sentences
    except Exception as e:
        logging.error(f"Error cargando {file_path}: {e}")
        return []

def get_valid_indices(src_parses, tgt_parses):
    """Obtiene índices de parses válidos"""
    valid_indices = []
    for i in range(len(src_parses)):
        if (src_parses[i] != "()" and src_parses[i] != "(ROOT)" and
            tgt_parses[i] != "()" and tgt_parses[i] != "(ROOT)" and 
            len(src_parses[i]) > 10 and len(tgt_parses[i]) > 10):
            valid_indices.append(i)
    return valid_indices

def generate_aesop_format(o_dir, src_sentences, src_parses, tgt_parses, tgt_sentences, height, split_name, exemplar_type):
    """Genera datos en formato AESOP con barra de progreso"""
    if height == 0:
        direc_path = f"{o_dir}/{exemplar_type}/full"
        height_str = "Full"
    else:
        direc_path = f"{o_dir}/{exemplar_type}/H{height}"
        height_str = f"H{height}"
    
    os.makedirs(direc_path, exist_ok=True)

    source_file = f"{direc_path}/{split_name}.source"
    target_file = f"{direc_path}/{split_name}.target"
    
    valid_count = 0
    total_count = 0
    
    with open(source_file, "w", encoding="utf-8") as output_source, \
         open(target_file, "w", encoding="utf-8") as output_tgt:

        # Barra de progreso para generación
        with tqdm(total=len(src_sentences), desc=f"📁 {height_str:6}", unit="sent", ncols=80) as pbar:
            for i in range(len(src_sentences)):
                total_count += 1
                src_sent = src_sentences[i]
                src_parse_full = src_parses[i]

                # Aplicar poda AESOP
                if height > 0:
                    tgt_pruned = prune_tree_aesop_style(tgt_parses[i], height)
                else:
                    tgt_pruned = tgt_parses[i]

                # Formato AESOP
                source_line = f"{src_sent}<sep>{src_parse_full}<sep>{tgt_pruned}"
                target_line = f"{tgt_pruned}<sep>{tgt_sentences[i]}"

                is_valid, msg = validate_aesop_format(source_line, target_line)
                if is_valid:
                    output_source.write(source_line + "\n")
                    output_tgt.write(target_line + "\n")
                    valid_count += 1
                    
                pbar.update(1)
                pbar.set_postfix({'Valid': valid_count})

    logging.info(f"✅ {split_name} {height_str}: {valid_count}/{total_count} instancias válidas")
    return valid_count

def generate_adaptive_version(o_dir, src_sentences, src_parses, tgt_sentences, split_name, level_data):
    """Genera versión con selección adaptativa"""
    direc_path = f"{o_dir}/adaptive/H2"
    os.makedirs(direc_path, exist_ok=True)

    level_dict, freq_dict = level_data
    
    if not level_dict or not freq_dict:
        logging.error("No hay datos de frecuencia para selección adaptativa")
        return

    source_file = f"{direc_path}/{split_name}.source"
    target_file = f"{direc_path}/{split_name}.target"
    
    valid_count = 0
    
    with open(source_file, "w", encoding="utf-8") as output_source, \
         open(target_file, "w", encoding="utf-8") as output_tgt:

        with tqdm(total=len(src_sentences), desc="🎯 Adaptive", unit="sent", ncols=80) as pbar:
            for i in range(len(src_sentences)):
                src_sent = src_sentences[i]
                src_parse_full = src_parses[i]
                src_parse_pruned = prune_tree_aesop_style(src_parse_full, 2)

                selected_parses = aesop_adaptive_selection(
                    level_dict, freq_dict, src_parse_pruned, 
                    k=AESOP_CONFIG['adaptive_k'], 
                    m=AESOP_CONFIG['adaptive_m']
                )

                for target_parse in selected_parses:
                    source_line = f"{src_sent}<sep>{src_parse_full}<sep>{target_parse}"
                    target_line = f"{target_parse}<sep>{tgt_sentences[i]}"

                    is_valid, msg = validate_aesop_format(source_line, target_line)
                    if is_valid:
                        output_source.write(source_line + "\n")
                        output_tgt.write(target_line + "\n")
                        valid_count += 1
                        
                pbar.update(1)
                pbar.set_postfix({'Generated': valid_count})

    logging.info(f"✅ Adaptive {split_name}: {valid_count} instancias generadas")

def save_frequency_stats(output_dir, src_parses, tgt_parses, height):
    """Guarda estadísticas de frecuencia"""
    path = f"{output_dir}/frequency_stats"
    os.makedirs(path, exist_ok=True)

    src_pruned = [prune_tree_aesop_style(parse, height) for parse in src_parses]
    tgt_pruned = [prune_tree_aesop_style(parse, height) for parse in tgt_parses]

    frequency_dict = Counter()
    for src, tgt in zip(src_pruned, tgt_pruned):
        safe_src = src.replace('\t', ' ').replace('\n', ' ').strip()
        safe_tgt = tgt.replace('\t', ' ').replace('\n', ' ').strip()
        frequency_dict[(safe_src, safe_tgt)] += 1

    with open(f"{path}/freq_H{height}.txt", "w", encoding="utf-8") as f:
        for (src, tgt), count in frequency_dict.items():
            if count >= 1:
                f.write(f"{src}\t{tgt}\t{count}\n")
    
    logging.info(f"📊 Estadísticas H{height} guardadas: {len(frequency_dict)} pares únicos")

def process_split(input_dir, output_dir, split_name, use_template, gpu_id, progress_tracker):
    """Procesa un split completo de forma secuencial"""
    progress_tracker.start_split(split_name)
    
    src_file = f"{input_dir}/{split_name}/src.txt"
    tgt_file = f"{input_dir}/{split_name}/tgt.txt"
    
    if not all(os.path.exists(f) for f in [src_file, tgt_file]):
        logging.warning(f"⚠️ Archivos no encontrados para {split_name}")
        progress_tracker.end_split(False)
        return False

    try:
        # Cargar oraciones
        src_sentences = load_sentences(src_file)
        tgt_sentences = load_sentences(tgt_file)
        
        if not src_sentences or not tgt_sentences:
            logging.warning(f"⚠️ No hay oraciones en {split_name}")
            progress_tracker.end_split(False)
            return False

        logging.info(f"📊 Estadísticas: {len(src_sentences)} fuente, {len(tgt_sentences)} objetivo")

        # Inicializar parser una sola vez
        parser = russian_parsetree_extractor(gpu_id=gpu_id)
        
        # Procesar archivos secuencialmente con barras de progreso
        print(f"\n🔧 Procesando oraciones fuente...")
        src_pure_parses, src_full_parses = parser.run(src_file)
        torch.cuda.empty_cache()
        
        print(f"\n🔧 Procesando oraciones objetivo...")
        tgt_pure_parses, tgt_full_parses = parser.run(tgt_file)
        torch.cuda.empty_cache()
        
        # Limpiar parser
        parser.cleanup()
        
        # Obtener índices válidos
        valid_indices = get_valid_indices(src_full_parses, tgt_full_parses)
        logging.info(f"✅ {len(valid_indices)}/{len(src_sentences)} oraciones con parse válido")

        if len(valid_indices) == 0:
            logging.error("❌ No hay oraciones válidas para procesar")
            progress_tracker.end_split(False)
            return False

        if use_template == "N":
            print(f"\n🔄 Generando versiones AESOP...")
            # Barra de progreso para alturas
            for height in tqdm(AESOP_CONFIG['heights'], desc="📈 Alturas", ncols=60):
                generate_aesop_format(
                    output_dir,
                    [src_sentences[i] for i in valid_indices],
                    [src_full_parses[i] for i in valid_indices],
                    [tgt_full_parses[i] for i in valid_indices],
                    [tgt_sentences[i] for i in valid_indices],
                    height, split_name, "non-exemplar"
                )
            
            if split_name == "train":
                print(f"\n💾 Guardando estadísticas...")
                save_frequency_stats(output_dir, src_full_parses, tgt_full_parses, 2)
            elif split_name in ["val", "test"]:
                print(f"\n🎯 Generando versión adaptativa...")
                level_data = load_frequency_stats(output_dir, 2)
                generate_adaptive_version(
                    output_dir,
                    [src_sentences[i] for i in valid_indices],
                    [src_full_parses[i] for i in valid_indices],
                    [tgt_sentences[i] for i in valid_indices],
                    split_name, level_data
                )
        else:
            print(f"\n👥 Generando versión con ejemplares...")
            exemplar_file = f"{input_dir}/{split_name}/ref.txt" if split_name == "test" else f"{input_dir}/{split_name}/tgt.txt"
            if os.path.exists(exemplar_file):
                logging.info(f"📚 Usando ejemplares de: {exemplar_file}")
                exemplar_sentences = load_sentences(exemplar_file)
                
                # Procesar ejemplares
                exemplar_parser = russian_parsetree_extractor(gpu_id=gpu_id)
                exemplar_pure_parses, exemplar_full_parses = exemplar_parser.run(exemplar_file)
                exemplar_parser.cleanup()
                torch.cuda.empty_cache()
                
                for height in tqdm(AESOP_CONFIG['heights'], desc="📈 Alturas Ejemplar", ncols=60):
                    generate_aesop_format(
                        output_dir,
                        [src_sentences[i] for i in valid_indices],
                        [src_full_parses[i] for i in valid_indices],
                        [exemplar_full_parses[i] for i in valid_indices],
                        [tgt_sentences[i] for i in valid_indices],
                        height, split_name, "exemplar"
                    )
            else:
                logging.warning(f"⚠️ Archivo de ejemplares no encontrado: {exemplar_file}")

        progress_tracker.end_split(True)
        return True

    except Exception as e:
        logging.error(f"❌ Error procesando {split_name}: {e}")
        progress_tracker.end_split(False)
        return False

# --- EJECUCIÓN PRINCIPAL ---
if __name__ == '__main__':
    # Limpiar terminal
    os.system('clear' if os.name == 'posix' else 'cls')
    
    print("🚀" + "="*70)
    print("🚀           AESOP DATA PROCESSOR - CON MEDIDOR DE PROGRESO")
    print("🚀" + "="*70)
    
    # Validar argumentos
    if not args.input_dir or not args.output_dir:
        print("❌ Error: Se requieren --input_dir y --output_dir")
        sys.exit(1)
    
    if not os.path.exists(args.input_dir):
        print(f"❌ El directorio de entrada no existe: {args.input_dir}")
        sys.exit(1)
    
    # Crear directorio de salida
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"\n📂 Input:  {args.input_dir}")
    print(f"📂 Output: {args.output_dir}")
    print(f"🔧 Template: {args.use_template}")
    print(f"🎮 GPU: {args.gpu_id}")
    print(f"⏰ Inicio: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)
    
    # Inicializar tracker de progreso
    progress_tracker = ProgressTracker(total_splits=3)
    
    # Procesar cada split secuencialmente
    splits = ["train", "val", "test"]
    results = []
    
    for split in splits:
        # Mostrar progreso global antes de cada split
        progress_percent, eta = progress_tracker.get_global_progress()
        print(f"\n📊 PROGRESO GLOBAL: {progress_percent:.1f}% | ETA: {eta}")
        
        success = process_split(args.input_dir, args.output_dir, split, args.use_template, args.gpu_id, progress_tracker)
        results.append((split, success))
    
    # Reporte final
    total_time = time.time() - progress_tracker.start_time
    print("\n" + "="*70)
    print("🎉 PROCESAMIENTO COMPLETADO")
    print("="*70)
    
    successful_splits = [split for split, success in results if success]
    failed_splits = [split for split, success in results if not success]
    
    print(f"⏰ Tiempo total: {total_time:.1f}s ({total_time/60:.1f} minutos)")
    print(f"✅ Splits exitosos: {len(successful_splits)}/{len(splits)}")
    
    if successful_splits:
        print(f"   ✅ {', '.join(successful_splits)}")
    if failed_splits:
        print(f"   ❌ {', '.join(failed_splits)}")
    
    print(f"📊 Tiempo promedio por split: {total_time/len(splits):.1f}s")
    print(f"🎯 Finalizado: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)
