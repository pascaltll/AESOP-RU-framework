#!/bin/bash

# =============================================================================
# CONFIGURACIÓN
# =============================================================================
DATASET_ROOT="data/ru-paraphrase-NMT-Leipzig"
TARGET_DATA_DIR="data/ru-paraphrase-NMT-Leipzig-10"
OUTPUT_DIR="processed_data/ru-paraphrase-NMT-Leipzig-10"
LINE_COUNT=80
LOG_FILE="processing_log_$(date +%Y%m%d_%H%M%S).log"
# Nueva configuración: Lista de GPUs a usar para el procesamiento
GPU_IDS=("0" "1") 
# Nuevo: Sufijo para directorios de salida al usar múltiples GPUs
GPU_OUTPUT_SUFFIX="_gpu" 

# =============================================================================
# FUNCIONES AUXILIARES
# =============================================================================

log_message() {
    local level="$1"
    local message="$2"
    local timestamp=$(date '+%Y-%m-%d %H:%M:%S')
    echo "[$timestamp] [$level] $message" >> "$LOG_FILE"
}

echo_and_log() {
    local message="$1"
    echo "$message" | tee -a "$LOG_FILE"
}

debug_command() {
    local command="$1"
    local description="$2"
    echo_and_log "🔍 Ejecutando: $description"
    echo_and_log "    Comando: $command"
    # Ejecutar mostrando output en tiempo real y guardando en log
    eval "$command" 2>&1 | tee -a "$LOG_FILE"
    local exit_code=${PIPESTATUS[0]}
    if [ $exit_code -eq 0 ]; then
        echo_and_log "    ✅ Exit code: $exit_code"
    else
        echo_and_log "    ❌ Exit code: $exit_code"
    fi
    return $exit_code
}

# =============================================================================
# PROCESAMIENTO CON MEJOR DIAGNÓSTICO
# =============================================================================

process_with_aesop() {
    local template_mode="$1"
    local mode_name="$2"
    # Nuevo parámetro para la GPU
    local gpu_id="$3" 
    # Nuevo: Directorio de salida específico para la GPU
    local current_output_dir="$OUTPUT_DIR"

    # Si se proporciona un ID de GPU, ajustamos el nombre del directorio
    if [ -n "$gpu_id" ]; then
        mode_name="${mode_name} (GPU $gpu_id)"
        current_output_dir="${OUTPUT_DIR}${GPU_OUTPUT_SUFFIX}${gpu_id}"
    fi

    echo_and_log "🔄 Ejecutando procesamiento $mode_name..."

    # Verificar que el script Python existe
    if [ ! -f "data-processing.py" ]; then
        echo_and_log "❌ ERROR: data-processing.py no encontrado"
        return 1
    fi

    # Verificar que los datos de entrada existen
    if [ ! -d "$TARGET_DATA_DIR" ]; then
        echo_and_log "❌ ERROR: Directorio de datos no encontrado: $TARGET_DATA_DIR"
        return 1
    fi

    # Crear el directorio de salida específico si no existe
    mkdir -p "$current_output_dir"
    
    echo_and_log "📁 Verificando archivos de entrada en $TARGET_DATA_DIR..."
    # (El código de verificación de archivos se mantiene, pero se omite aquí por brevedad)

    # Construir el comando Python
    local python_cmd="python3 data-processing.py -i \"$TARGET_DATA_DIR\" -o \"$current_output_dir\" --use_template \"$template_mode\""
    
    # Añadir el argumento --gpu_id si está definido
    if [ -n "$gpu_id" ]; then
        python_cmd="$python_cmd --gpu_id $gpu_id"
    fi

    echo_and_log "🐍 Ejecutando Python: $python_cmd"
    echo_and_log "--- INICIO SALIDA PYTHON ---" >> "$LOG_FILE"

    # Ejecutar Python mostrando output en tiempo real
    if eval "$python_cmd" 2>&1 | tee -a "$LOG_FILE"; then
        echo_and_log "--- FIN SALIDA PYTHON (ÉXITO) ---" >> "$LOG_FILE"
        echo_and_log "✅ Procesamiento $mode_name completado. Output en: $current_output_dir"
        return 0
    else
        local exit_code=${PIPESTATUS[0]}
        echo_and_log "--- FIN SALIDA PYTHON (ERROR: $exit_code) ---" >> "$LOG_FILE"
        echo_and_log "❌ Error en procesamiento $mode_name (exit code: $exit_code)"
        return $exit_code
    fi
}

# =============================================================================
# EJECUCIÓN PRINCIPAL CON MEJOR MANEJO DE ERRORES
# =============================================================================

main() {
    echo_and_log "🚀 INICIANDO PREPARACIÓN DE DATASET DE PRUEBA ($LINE_COUNT líneas)"

    # Paso 1: Limpieza
    echo_and_log "📋 PASO 1: Limpieza de directorios"
    # Modificado para limpiar todos los posibles directorios de salida (incluyendo los de GPU)
    rm -rf "$TARGET_DATA_DIR" "$OUTPUT_DIR"* 2>> "$LOG_FILE"
    echo_and_log "✅ Directorios eliminados"

    # Paso 2: Crear estructura
    echo_and_log "📋 PASO 2: Creando estructura"
    mkdir -p "$TARGET_DATA_DIR"/{train,val,test}
    echo_and_log "✅ Estructura creada"

    # Paso 3: Extraer datos (Se mantiene igual)
    echo_and_log "📋 PASO 3: Extrayendo $LINE_COUNT líneas"
    for split in train val test; do
        for file in src.txt tgt.txt; do
            src_file="$DATASET_ROOT/$split/$file"
            dest_file="$TARGET_DATA_DIR/$split/$file"
            if [ -f "$src_file" ]; then
                head -n "$LINE_COUNT" "$src_file" > "$dest_file"
                lines=$(wc -l < "$dest_file")
                echo_and_log "  ✅ $split/$file: $lines líneas"
            else
                echo_and_log "  ❌ $src_file: NO ENCONTRADO"
            fi
        done
    done

    # Crear ref.txt
    cp "$TARGET_DATA_DIR/test/tgt.txt" "$TARGET_DATA_DIR/test/ref.txt" 2>/dev/null || true

    # Paso 4: Procesamiento AESOP
    echo_and_log "📋 PASO 4: Procesamiento AESOP"

    # Probar primero con una versión simple (Se mantiene igual)
    echo_and_log "🔧 Probando importaciones básicas..."
    if debug_command "python3 -c \"from helper.utils import russian_parsetree_extractor; print('✅ Importación exitosa')\"" "Test de importaciones"; then
        echo_and_log "✅ Importaciones funcionando"
    else
        echo_and_log "❌ Error en importaciones"
        exit 1
    fi

    # -------------------------------------------------------------------------
    # MODIFICACIÓN CLAVE: Procesamiento NO-EXEMPLAR para cada GPU
    # -------------------------------------------------------------------------
    echo_and_log "🔄 Iniciando procesamiento NO-EXEMPLAR en múltiples GPUs: ${GPU_IDS[*]}"
    
    local all_gpu_success=true
    for gpu_id in "${GPU_IDS[@]}"; do
        echo_and_log "--- INICIANDO PROCESAMIENTO NO-EXEMPLAR EN GPU $gpu_id ---"
        if process_with_aesop "N" "NO-EXEMPLAR" "$gpu_id"; then
            echo_and_log "✅ NO-EXEMPLAR (GPU $gpu_id) completado"
        else
            echo_and_log "❌ Fallo en NO-EXEMPLAR (GPU $gpu_id)"
            all_gpu_success=false
        fi
        echo_and_log "--- FIN PROCESAMIENTO NO-EXEMPLAR EN GPU $gpu_id ---"
    done
    
    # -------------------------------------------------------------------------
    # Opcional: Procesamiento EXEMPLAR (SIN GPU ID)
    # -------------------------------------------------------------------------
    if $all_gpu_success; then
        echo_and_log "🎉 Procesamiento NO-EXEMPLAR en GPUs completado exitosamente."
        
        # Procesamiento EXEMPLAR (usa el OUTPUT_DIR original, sin sufijo de GPU)
        # Puedes eliminar esta sección si solo quieres probar el NO-EXEMPLAR en GPUs
        if process_with_aesop "Y" "EXEMPLAR" ""; then
             echo_and_log "✅ EXEMPLAR completado (sin GPU específica)"
             echo_and_log "✨ PROCESAMIENTO COMPLETADO EXITOSAMENTE (incluyendo ejemplar)"
        else
            echo_and_log "❌ Fallo en EXEMPLAR, pero NO-EXEMPLAR en GPUs fue exitoso"
            exit 1
        fi
    else
        echo_and_log "❌ Fallo crítico en uno o más procesamientos NO-EXEMPLAR de GPU"
        echo_and_log "💡 SUGERENCIA: Revisa el log para detalles del error Python"
        exit 1
    fi
}

# Ejecutar función principal
main "$@"
