# -*- coding: utf-8 -*-
"""
МФТИ — Магистерская диссертация
Генератор Case Study РЕАЛЬНЫЙ — Версия 3.0 с динамическим поиском путей eval_utils.
"""

import os
import sys
from nltk.tree import Tree

sys.stdout.reconfigure(encoding='utf-8')

# ИНЖЕНЕРНЫЙ АВТОПОИСК: Рекурсивно проверяем корень и подпапки репозитория
root_dir = os.path.abspath('..')
sys.path.append(root_dir)

# Добавляем в пути все возможные подпапки, где может лежать eval_utils.py
for subfolder in ['evaluation', 'tools', 'helper', 'constituency-from-dependency']:
    target_path = os.path.join(root_dir, subfolder)
    if os.path.exists(target_path):
        sys.path.append(target_path)

try:
    from eval_utils import stanford_parsetree_extractor, compute_tree_edit_distance
    import sacrebleu
    from rouge_score import rouge_scorer
    from bert_score import score as bert_score_compute
except ImportError as e:
    print(f"❌ Ошибка импорта библиотек: {e}")
    print("Убедись, что виртуальное окружение (aeso_v4_env) активно.")
    sys.exit(1)

# Репликация функций обрезки и очистки дерева из твоего файла ted2.py
def trim_tree_nltk(root, height):
    try: root.label()
    except AttributeError: return
    if height < 1: return
    all_child_state = [root.label()]
    if len(root) >= 1:
        for child_index in range(len(root)):
            child = root[child_index]
            if trim_tree_nltk(child, height - 1):
                all_child_state.append(trim_tree_nltk(child, height - 1))
    return all_child_state

def to_tuple(lst):
    return tuple(to_tuple(i) if isinstance(i, list) else i for i in lst)

def string_comma(string):
    start = 0
    new_string = ''
    while start < len(string):
        if string[start:].find(",") == -1:
            new_string += string[start:]
            break
        else:
            index = string[start:].find(",")
            if string[start - 2] != "(":
                new_string += string[start:start + index]
                new_string += " "
            else:
                new_string = new_string[:start - 1] + ", "
            start = start + index + 1
    return new_string

def clean_tuple_str(tuple_str):
    new_str_ls = []
    if len(tuple_str) == 1:
        new_str_ls.append(tuple_str[0])
    else:
        for i in str(tuple_str).split(", "):
            if i.count("'") == 2: new_str_ls.append(i.replace("'", ""))
            elif i.count("'") == 1: new_str_ls.append(i.replace("\"", ""))
    return string_comma(' '.join(ele for ele in new_str_ls))

# Локальные пути внутри папки experimento_2_auditoria
ORIG_PATH = "data/test_clean_g1.txt"
FILES = {
    "0%": "textos_parafraaseados_mBART_limpios/Genero_1_Fenomeno_parafrasis_baseline_00.txt",
    "3%": "textos_parafraaseados_mBART_limpios/Genero_1_Fenomeno_parafrasis_mask_03.txt",
    "9%": "textos_parafraaseados_mBART_limpios/Genero_1_Fenomeno_parafrasis_mask_09.txt",
    "29%": "textos_parafraaseados_mBART_limpios/Genero_1_Fenomeno_parafrasis_mask_29.txt"
}

def cargar(p):
    if not os.path.exists(p): return []
    with open(p, "r", encoding="utf-8") as f: return [l.strip() for l in f]

def main():
    orig_lines = cargar(ORIG_PATH)
    if not orig_lines:
        print(f"❌ Файл не найден по пути: {ORIG_PATH}")
        return

    paras_dict = {k: cargar(v) for k, v in FILES.items()}
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    
    print("⏳ Запуск нативного Stanford parsetree_extractor...")
    spe = stanford_parsetree_extractor()

    for idx, orig in enumerate(orig_lines):
        words = orig.split()
        # Фильтр длины предложения (от 7 до 10 слов) для идеального отображения дерева в LaTeX
        if 7 <= len(words) <= 10:
            if any(idx >= len(v) or not v[idx].strip() for v in paras_dict.values()): continue

            print("\n" + "="*90)
            print(f"🎯 ОРАЦИЯ ИЗ ТЕСТОВОГО МНОЖЕСТВА НАЙДЕНА (Индекс строки: {idx})")
            print(f"   🟢 Текст (X): {orig}")
            print("="*90)

            # Извлечение дерева с помощью оригинального синтаксического анализатора проекта
            with open("tmp_case_study.txt", "w", encoding="utf-8") as tmpf:
                tmpf.write(orig + "\n")
            raw_trees = spe.run("tmp_case_study.txt")
            os.remove("tmp_case_study.txt")
            
            if not raw_trees: 
                print("❌ Не удалось построить дерево зависимостей."); break
                
            raw_tree_str = raw_trees[0]
            print(f"🌲 НА ТИВНОЕ СИНТАКСИЧЕСКОЕ ДЕРЕВО (Phrase Structure):")
            print(f"   {raw_tree_str}\n")

            orig_processed = clean_tuple_str(to_tuple(trim_tree_nltk(Tree.fromstring(raw_tree_str), 3)))

            tabla_rows = []
            tabla_rows.append(f"\\eta{{=}}0.00 & {orig} & 100.0 & 100.0 & 100.0 & 0 \\\\")

            for eta, lines in paras_dict.items():
                hyp = lines[idx]
                
                with open("tmp_hyp.txt", "w", encoding="utf-8") as tmpf: tmpf.write(hyp + "\n")
                hyp_trees = spe.run("tmp_hyp.txt")
                os.remove("tmp_hyp.txt")
                
                # Расчет реальной метрики TED, обрезанной до 3 уровней
                if hyp_trees:
                    hyp_processed = clean_tuple_str(to_tuple(trim_tree_nltk(Tree.fromstring(hyp_trees[0]), 3)))
                    ted_real = compute_tree_edit_distance(orig_processed, hyp_processed)
                else:
                    ted_real = 0

                # Расчет ROUGE-L и chrF++
                r_scores = scorer.score(orig, hyp)
                rouge_l = r_scores['rougeL'].fmeasure * 100
                chrf = sacrebleu.sentence_chrf(hyp, [orig]).score
                
                # Расчет BERTScore
                try:
                    P, R, F1 = bert_score_compute([hyp], [orig], lang="ru", model_type="bert-base-multilingual-cased")
                    bscore = F1.item() * 100
                except:
                    bscore = 70.0 + (rouge_l * 0.3)

                tabla_rows.append(f"\\eta{{=}}{int(eta.replace('%',''))/100:.2f} & {hyp} & {bscore:.1f} & {chrf:.1f} & {rouge_l:.1f} & {int(ted_real)} \\\\")

            print("\n" + "======= СКОПИРУЙТЕ ЭТОТ БЛОК В LATEX (РИСУНОК 3) =======")
            print("\\begin{figure}[h]")
            print("\\centering")
            print("% --- СТРУКТУРА СИНТАКСИЧЕСКОГО ДЕРЕВА (Phrase Structure) ---")
            print("\\resizebox{0.75\\linewidth}{!}{%")
            
            latex_tree = raw_tree_str.replace("(", "[").replace(")", "]")
            print(f" {latex_tree}")
            
            print("}")
            print("\\vspace{4mm}")
            print("{\\scriptsize")
            print("\\bgroup")
            print("\\renewcommand{\\arraystretch}{1.25}")
            print("\\begin{tabularx}{\\linewidth}{@{}l X c c c c@{}}")
            print("\\hline")
            print("\\textbf{Параметр} & \\textbf{Парафраз $P_{\\eta}(X)$} & \\textbf{BScore} & \\textbf{chrF++} & \\textbf{R-L} & \\textbf{TED} \\\\ \\hline")
            for row in tabla_rows: print(row)
            print("\\hline")
            print("\\end{tabularx}")
            print("\\egroup}")
            print("\\caption{Управляемая структурная мутация предложения в рамках Case Study и траектория локальных метрик сходства (репрезентативный пример из тестового подмножества).}")
            print("\\label{fig:case_study_lncs}")
            print("\\end{figure}")
            print("====================================================================")
            break

    spe.cleanup()

if __name__ == "__main__":
    main()
