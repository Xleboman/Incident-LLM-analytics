import pandas as pd
from pathlib import Path

OUTPUT_FILES = Path('../data/output_file/problem_report.xlsx')
SUMMARY_OUT = 'data/output_file/summary.txt'
REQUIRED_COLUMNS = [
    'municipality',
    'incident_text',
    'is_problem',
    'problem_summary',
    'severity'
]
OUTPUT_FILES.parent.mkdir(parents=True, exist_ok=True)

def upload_data(json_path: Path):
    df = pd.read_json(json_path)

    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise KeyError(f'Нет нужных полей: {missing}')

    true_vals = ['true', '1', 'да', 'yes']
    df['is_problem'] = df['is_problem'].astype(str).str.strip().str.lower().isin(true_vals)

    df['severity'] = pd.to_numeric(df['severity'], errors='coerce').fillna(1).astype(int)
    df.loc[df['severity'] < 1, 'severity'] = 1
    df.loc[df['severity'] > 5, 'severity'] = 5

    df['incident_text'] = df['incident_text'].fillna('')
    df['problem_summary'] = df['problem_summary'].fillna('')
    df['municipality'] = df['municipality'].fillna('').str.strip().str.lower()

    problems = df[df['is_problem']].copy()
    if problems.empty:
        pd.DataFrame({'Сообщение': ['Проблем не найдено']}).to_excel(
            OUTPUT_FILES,
            index=False,
            sheet_name='Результат'
        )

        with open(SUMMARY_OUT, 'w', encoding='utf-8') as f:
            f.write('Проблем не найдено.')

        return

    stats = problems.groupby('municipality').agg(
        total=('is_problem', 'count'),
        avg_sev=('severity', 'mean')
    ).reset_index()

    stats['weight'] = stats['total'] * stats['avg_sev']

    examples = {}
    for name, group in problems.groupby('municipality'):
        texts = group['incident_text'].head(3).tolist()
        examples[name] = '; '.join(texts)

    stats['sample_texts'] = stats['municipality'].map(examples)

    key_probs = {}
    for name, group in problems.groupby('municipality'):
        top = group['problem_summary'].value_counts().head(3)
        parts = [f'{prob} ({cnt})' for prob, cnt in top.items()]
        key_probs[name] = ', '.join(parts)

    stats['key_issues'] = stats['municipality'].map(key_probs)

    top10 = stats.sort_values('total', ascending=False).head(10)
    top3 = stats.sort_values('weight', ascending=False).head(3)

    top10.insert(0, 'rank', range(1, len(top10) + 1))
    top3.insert(0, 'rank', range(1, len(top3) + 1))

    with pd.ExcelWriter(OUTPUT_FILES, engine='openpyxl') as writer:
        top10.to_excel(writer, sheet_name='Топ-10', index=False)
        top3.to_excel(writer, sheet_name='Топ-3', index=False)

    lines = []
    lines.append('СПРАВКА О ПРОБЛЕМНЫХ РАЙОНАХ')
    lines.append('=' * 40)
    lines.append(f'Всего проблем: {len(problems)}, районов в топ-10: {len(top10)}')
    lines.append('')
    lines.append('Топ-3 критичных районов:')
    for _, row in top3.iterrows():
        lines.append(
            f'{int(row["rank"])}. {row["municipality"].title()} — {int(row["total"])} проблем, средняя тяжесть {row["avg_sev"]:.1f}')
        lines.append(f'   Основные проблемы: {row["key_issues"]}')
    lines.append('')
    lines.append('Рекомендация: обратить внимание на перечисленные районы.')
    text = '\n'.join(lines)
    with open(SUMMARY_OUT, 'w', encoding='utf-8') as f:
        f.write(text)