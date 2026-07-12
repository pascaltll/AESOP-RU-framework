import pandas as pd
import os
import sys

# --- CONFIGURACIÓN ---
# Directorio donde se asume que YA tienes los archivos train.csv, val.csv, test.csv
INPUT_DIR = "./data/original_csv/ru-paraphrase-NMT-Leipzig"
# Directorio donde se crearán los archivos de texto (src.txt, tgt.txt, ref.txt)
OUTPUT_DIR = "./data/ru-paraphrase-NMT-Leipzig"

def transform_and_save(split_name, input_file, output_dir):
    """
    Carga el CSV, extrae las columnas 'original' y 'ru', y las guarda en el
    formato .txt requerido (src, tgt/ref).
    """
    print(f"⚙️ Procesando {split_name} data...")
    input_path = os.path.join(INPUT_DIR, input_file)
    if not os.path.exists(input_path):
        print(f"❌ Error: Archivo de entrada no encontrado: {input_path}")
        print("Asegúrate de colocar tus archivos CSV originales en el directorio: ./data/original_csv/")
        return

    # 1. Cargar datos y validar columnas
    try:
        df = pd.read_csv(input_path, encoding='utf-8')
        required_columns = {'original', 'ru'}
        if not required_columns.issubset(df.columns):
            missing = required_columns - set(df.columns)
            print(f"❌ Error: Columnas faltantes en {input_path}: {missing}")
            return
    except Exception as e:
        print(f"❌ Error al leer {input_path}: {e}")
        return

    # 2. Crear subdirectorio de salida
    split_output_dir = os.path.join(output_dir, split_name)
    os.makedirs(split_output_dir, exist_ok=True)

    # 3. Mapeo de columnas a archivos de salida
    # Columna 'original' -> src.txt
    src_path = os.path.join(split_output_dir, "src.txt")
    df['original'].to_csv(src_path, index=False, header=False, encoding='utf-8')
    print(f" -> Creado {split_name}/src.txt ({len(df)} líneas)")

    # Columna 'ru' -> tgt.txt (para train/val) o tgt.txt (para test, consistent with AESOP)
    target_file_name = "tgt.txt"  # Unified to tgt.txt for all splits
    target_path = os.path.join(split_output_dir, target_file_name)
    df['ru'].to_csv(target_path, index=False, header=False, encoding='utf-8')
    print(f" -> Creado {split_name}/{target_file_name} ({len(df)} líneas)")

if __name__ == "__main__":
    # 0. Preparación de directorios
    if not os.path.exists(INPUT_DIR):
        os.makedirs(INPUT_DIR)
        print(f"AVISO: Se ha creado el directorio {INPUT_DIR}. Por favor, coloca tus CSVs originales dentro de él.")
        sys.exit(1)  # Detenemos la ejecución hasta que se coloquen los archivos.

    print(f"🚀 Iniciando la transformación de CSVs a archivos de texto en {OUTPUT_DIR}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Verificar existencia de archivos CSV antes de procesar
    csv_files = {'train.csv', 'val.csv', 'test.csv'}
    missing_files = csv_files - set(os.listdir(INPUT_DIR))
    if missing_files:
        print(f"❌ Error: Archivos CSV no encontrados en {INPUT_DIR}: {missing_files}")
        sys.exit(1)

    # Procesar Train
    transform_and_save("train", "train.csv", OUTPUT_DIR)
    # Procesar Validation
    transform_and_save("val", "val.csv", OUTPUT_DIR)
    # Procesar Test
    transform_and_save("test", "test.csv", OUTPUT_DIR)

    print("\n✨ Transformación completa. Los archivos de texto están listos para ser usados por combo-processes.sh")
